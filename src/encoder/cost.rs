//! How expensive a choice is: how far the prediction is off, and how many bits it
//! takes to tell the decoder about it.

use super::transform::{Values, difference, transpose};
use crate::inter::MotionVector;
use crate::sample::Sample;

/// Converts bits to the unit of [`sad`] and [`satd`].
#[derive(Debug, Clone, Copy)]
pub(super) struct Lambda(u32);

impl Lambda {
    /// It doubles with the step size of the quantizer, every 6 steps.
    pub fn new(qp: u8) -> Lambda {
        const SIXTEENTHS: [u32; 6] = [24, 27, 30, 34, 38, 43];
        Lambda(SIXTEENTHS[usize::from(qp % 6)] << (qp / 6) >> 2)
    }

    pub fn cost(self, bits: u32) -> u32 {
        (self.0 * bits + 8) >> 4
    }
}

/// Length of `se(v)`, which is close enough for CABAC.
pub(super) fn signed_bits(value: i32) -> u32 {
    2 * (2 * value.unsigned_abs() + 1).ilog2() + 1
}

/// The cost of coding a motion vector relative to another.
pub(super) fn vector_cost(lambda: Lambda, vector: MotionVector, predicted: MotionVector) -> u32 {
    let bits = |value: i16, predicted: i16| signed_bits(i32::from(value) - i32::from(predicted));
    lambda.cost(bits(vector.x, predicted.x) + bits(vector.y, predicted.y))
}

/// Samples in rows of `stride`.
#[derive(Clone, Copy)]
pub(super) struct Block<'a> {
    pub samples: &'a [u8],
    pub stride: usize,
}

impl<'a> Block<'a> {
    /// The one that starts further to the right and below.
    #[inline(always)]
    pub fn from(self, x: usize, y: usize) -> Block<'a> {
        Block {
            samples: &self.samples[y * self.stride + x..],
            ..self
        }
    }

    /// The first samples of a row.
    #[inline(always)]
    pub fn row<const W: usize>(self, y: usize) -> &'a [u8; W] {
        let row = self.samples[y * self.stride..].first_chunk();
        row.expect("blocks are complete")
    }
}

/// Sum of absolute differences of a block that is 4, 8 or 16 samples wide.
pub(super) fn sad(a: Block, b: Block, (width, height): (usize, usize)) -> u32 {
    match width {
        16 => sad_of_width::<16>(a, b, height),
        8 => sad_of_width::<8>(a, b, height),
        _ => sad_of_width::<4>(a, b, height),
    }
}

#[inline(never)]
fn sad_of_width<const W: usize>(a: Block, b: Block, height: usize) -> u32 {
    let mut sum = 0;
    for y in 0..height {
        let (a, b) = (a.row::<W>(y), b.row::<W>(y));
        // The compiler knows an instruction for this.
        let mut row = 0;
        for x in 0..W {
            row += u32::from(a[x].abs_diff(b[x]));
        }
        sum += row;
    }
    sum
}

/// Sum of the squares of all differences.
pub(super) fn squares(a: Block, b: Block, (width, height): (usize, usize)) -> u32 {
    match width {
        16 => squares_of_width::<16>(a, b, height),
        8 => squares_of_width::<8>(a, b, height),
        _ => squares_of_width::<4>(a, b, height),
    }
}

#[inline(never)]
fn squares_of_width<const W: usize>(a: Block, b: Block, height: usize) -> u32 {
    let mut sum = 0;
    for y in 0..height {
        let (a, b) = (a.row::<W>(y), b.row::<W>(y));
        for x in 0..W {
            let difference = i16::from(a[x]) - i16::from(b[x]);
            sum += i32::from(difference) * i32::from(difference);
        }
    }
    sum as u32
}

/// The same with less weight for errors in fine detail, which are harder to see: a part of it
/// comes from the averages of 2x2 and of 4x4 samples, where such errors cancel each other out.
pub(super) fn visible_squares(a: Block, b: Block, (width, height): (usize, usize)) -> f32 {
    let [fine, medium, coarse] = match width {
        16 => squares_by_scale::<16, 8>(a, b, height),
        8 => squares_by_scale::<8, 4>(a, b, height),
        _ => squares_by_scale::<4, 2>(a, b, height),
    };
    // The last two are for the sums of 4 and of 16 samples.
    0.2 * fine as f32 + 0.5 / 4.0 * medium as f32 + 0.3 / 16.0 * coarse as f32
}

/// The sums of the squares of all differences, and of their sums for 2x2 and for 4x4 samples.
#[inline(never)]
fn squares_by_scale<const W: usize, const HALF: usize>(
    a: Block,
    b: Block,
    height: usize,
) -> [i32; 3] {
    let square = |value: i16| i32::from(value) * i32::from(value);
    let mut sums = [0; 3];
    for y in (0..height).step_by(4) {
        let mut coarse = [0; HALF];
        for y in [y, y + 2] {
            let mut medium = [0; HALF];
            for y in [y, y + 1] {
                let (a, b) = (a.row::<W>(y), b.row::<W>(y));
                for (i, sum) in medium.iter_mut().enumerate() {
                    let (even, odd) = even_and_odd(a, b, i);
                    sums[0] += square(even) + square(odd);
                    *sum += even + odd;
                }
            }
            for i in 0..HALF {
                sums[1] += square(medium[i]);
                coarse[i] += medium[i];
            }
        }
        for pair in coarse.chunks_exact(2) {
            sums[2] += square(pair[0] + pair[1]);
        }
    }
    sums
}

/// The same with the average of two blocks as the second one.
pub(super) fn sad_of_average(a: Block, b: [Block; 2], (width, height): (usize, usize)) -> u32 {
    match width {
        16 => sad_of_average_of_width::<16>(a, b, height),
        8 => sad_of_average_of_width::<8>(a, b, height),
        _ => sad_of_average_of_width::<4>(a, b, height),
    }
}

#[inline(never)]
fn sad_of_average_of_width<const W: usize>(a: Block, [b, c]: [Block; 2], height: usize) -> u32 {
    let mut sum = 0;
    for y in 0..height {
        let (a, b, c) = (a.row::<W>(y), b.row::<W>(y), c.row::<W>(y));
        let mut row = 0;
        for x in 0..W {
            row += u32::from(a[x].abs_diff(u8::average(b[x], c[x])));
        }
        sum += row;
    }
    sum
}

/// Differences on their way through the Hadamard transform: four blocks of 4x4 samples,
/// each with its columns in two lanes of both halves of a row. In this order, each step
/// does the same to all lanes, and the compiler can use vector instructions.
type Group = [[i16; 16]; 4];

/// Sum of absolute differences after a Hadamard transform of each 4x4 block, which
/// is closer to what the difference costs than [`sad`]. Both numbers must be
/// multiples of 4.
pub(super) fn satd(a: Block, b: Block, (width, height): (usize, usize)) -> u32 {
    let mut groups = [[[0; 16]; 4]; 4];
    let groups = &mut groups[..width * height / 64];
    match width {
        16 => start_transform_16(a, b, groups),
        8 if height % 8 == 0 => start_transform_8(a, b, groups),
        _ => return satd_of_small_blocks(a, b, (width, height)),
    }
    finish_transform(groups)
}

/// The same for a 4x4 block with each of four predictions, which are next to each other.
pub(super) fn satd_of_four(source: Block, predictions: &[[u8; 16]; 4]) -> [u32; 4] {
    let mut sources = [[0; 16]; 4];
    for (y, row) in sources.iter_mut().enumerate() {
        let source = source.row::<4>(y);
        for part in row.chunks_exact_mut(4) {
            part.copy_from_slice(source);
        }
    }
    let [sources, predictions] = [&sources, predictions].map(|rows| Block {
        samples: rows.as_flattened(),
        stride: 16,
    });
    let mut group = [[[0; 16]; 4]];
    start_transform_16(sources, predictions, &mut group);
    let mut sums = [0; 8];
    for row in &group[0] {
        for i in 0..8 {
            sums[i] += larger(row[2 * i], row[2 * i + 1]);
        }
    }
    [0, 1, 2, 3].map(|i| (sums[i] + sums[4 + i]) as u32)
}

/// The differences of two samples next to each other. This is how the compiler finds the
/// even and the odd columns of a row.
#[inline(always)]
fn even_and_odd(a: &[u8], b: &[u8], i: usize) -> (i16, i16) {
    let pair = |row: &[u8]| u16::from_le_bytes([row[2 * i], row[2 * i + 1]]);
    let (a, b) = (pair(a), pair(b));
    let even = (a & 0xff) as i16 - (b & 0xff) as i16;
    (even, (a >> 8) as i16 - (b >> 8) as i16)
}

/// All of the transform but one step along the rows. The differences are 16 samples wide,
/// and each group has four rows of them.
#[inline(never)]
fn start_transform_16(a: Block, b: Block, groups: &mut [Group]) {
    for (i, group) in groups.iter_mut().enumerate() {
        let mut rows = [[0; 16]; 4];
        for (y, row) in rows.iter_mut().enumerate() {
            let (a, b) = (a.row::<16>(4 * i + y), b.row::<16>(4 * i + y));
            for i in 0..8 {
                let (even, odd) = even_and_odd(a, b, i);
                row[i] = even + odd;
                row[8 + i] = even - odd;
            }
        }
        transform_columns(&rows, group);
    }
}

/// The same for 8 columns. Each group has eight rows, with the upper four on the left.
#[inline(never)]
fn start_transform_8(a: Block, b: Block, groups: &mut [Group]) {
    for (i, group) in groups.iter_mut().enumerate() {
        let mut rows = [[0; 16]; 4];
        for y in 0..8 {
            let (a, b) = (a.row::<8>(8 * i + y), b.row::<8>(8 * i + y));
            let row = &mut rows[y % 4];
            let start = y / 4 * 8;
            for i in 0..4 {
                let (even, odd) = even_and_odd(a, b, i);
                row[start + i] = even + odd;
                row[start + 4 + i] = even - odd;
            }
        }
        transform_columns(&rows, group);
    }
}

#[inline(always)]
fn transform_columns(rows: &Group, out: &mut Group) {
    for x in 0..16 {
        let [a, b, c, d] = [0, 1, 2, 3].map(|y: usize| rows[y][x]);
        let (p, q, r, s) = (a + b, a - b, c + d, c - d);
        (out[0][x], out[1][x]) = (p + r, q + s);
        (out[2][x], out[3][x]) = (p - r, q - s);
    }
}

/// The last step and the sum of the absolute values, halved.
#[inline(never)]
fn finish_transform(groups: &[Group]) -> u32 {
    let larger = |row: &[i16; 16], i: usize| larger(row[2 * i], row[2 * i + 1]);
    let mut sum = 0;
    for [a, b, c, d] in groups {
        for i in 0..8 {
            sum += i32::from(larger(a, i) + larger(b, i) + larger(c, i) + larger(d, i));
        }
    }
    sum as u32
}

fn satd_of_small_blocks(a: Block, b: Block, (width, height): (usize, usize)) -> u32 {
    let mut sum = 0;
    for y in (0..height).step_by(4) {
        for x in (0..width).step_by(4) {
            sum += satd_4x4(a.from(x, y), b.from(x, y));
        }
    }
    sum
}

/// The same with a transform of each 8x8 block. This tells what the difference costs
/// with the 8x8 transform.
pub(super) fn satd_8x8(a: Block, b: Block, (width, height): (usize, usize)) -> u32 {
    let mut sum = 0;
    for y in (0..height).step_by(8) {
        for x in (0..width).step_by(8) {
            let (mut differences, mut values) = ([0; 64], [0; 64]);
            difference(a.from(x, y), b.from(x, y), &mut differences);
            hadamard_columns(&differences, &mut values);
            transpose(&values, &mut differences);
            sum += finish_hadamard(&differences).div_ceil(2);
        }
    }
    sum
}

/// All steps for eight values but the last one, which is for neighbours.
#[inline(always)]
fn start_hadamard(values: &Values, x: usize) -> [i16; 8] {
    let value = |y: usize| values[y * 8 + x];
    let (a, b) = (value(0) + value(4), value(0) - value(4));
    let (c, d) = (value(1) + value(5), value(1) - value(5));
    let (e, f) = (value(2) + value(6), value(2) - value(6));
    let (g, h) = (value(3) + value(7), value(3) - value(7));
    [a + e, c + g, a - e, c - g, b + f, d + h, b - f, d - h]
}

#[inline(never)]
fn hadamard_columns(values: &Values, out: &mut Values) {
    for x in 0..8 {
        let row = start_hadamard(values, x);
        for y in 0..4 {
            out[2 * y * 8 + x] = row[2 * y] + row[2 * y + 1];
            out[(2 * y + 1) * 8 + x] = row[2 * y] - row[2 * y + 1];
        }
    }
}

/// The same with the sum of the absolute values, halved.
#[inline(never)]
fn finish_hadamard(values: &Values) -> u32 {
    let mut parts = [0; 32];
    for x in 0..8 {
        let row = start_hadamard(values, x);
        for y in 0..4 {
            parts[y * 8 + x] = larger(row[2 * y], row[2 * y + 1]);
        }
    }
    parts.iter().map(|&part| i32::from(part)).sum::<i32>() as u32
}

/// Half of |a + b| + |a - b|, which is the larger one of |a| and |b|.
#[inline(always)]
fn larger(a: i16, b: i16) -> i16 {
    a.max(b).max(-a.min(b))
}

fn satd_4x4(a: Block, b: Block) -> u32 {
    let mut rows = [[0i16; 4]; 4];
    for (y, row) in rows.iter_mut().enumerate() {
        let a = &a.samples[y * a.stride..][..4];
        let b = &b.samples[y * b.stride..][..4];
        for x in 0..4 {
            row[x] = i16::from(a[x]) - i16::from(b[x]);
        }
    }
    // Once down the columns, and again after turning the block around.
    for _ in 0..2 {
        let [a, b, c, d] = rows;
        for x in 0..4 {
            let (p, q) = (a[x] + b[x], a[x] - b[x]);
            let (r, s) = (c[x] + d[x], c[x] - d[x]);
            (rows[0][x], rows[1][x], rows[2][x], rows[3][x]) = (p + r, q + s, p - r, q - s);
        }
        rows = std::array::from_fn(|y| std::array::from_fn(|x| rows[x][y]));
    }
    let sum: u32 = (rows.as_flattened().iter())
        .map(|value| u32::from(value.unsigned_abs()))
        .sum();
    sum.div_ceil(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(samples: &[u8]) -> Block<'_> {
        Block {
            samples,
            stride: 16,
        }
    }

    #[test]
    fn differences() {
        let (a, mut b) = ([10; 256], [13; 256]);
        assert_eq!(sad(block(&a), block(&b), (16, 16)), 3 * 256);
        // Flat differences only have one coefficient in each block.
        assert_eq!(satd(block(&a), block(&b), (16, 16)), 16 * 24);
        b = a;
        b[17] = 0;
        assert_eq!(sad(block(&b), block(&a), (16, 16)), 10);
        assert_eq!(sad(block(&b), block(&a), (4, 2)), 10);
        assert_eq!(sad(block(&b), block(&a), (8, 1)), 0);
        assert_eq!(satd(block(&b), block(&a), (16, 16)), 80);
        assert_eq!(satd_8x8(block(&b), block(&a), (16, 16)), 160);
    }

    /// What changes the average of an area counts more than what does not.
    #[test]
    fn fine_detail_is_less_visible() {
        let a = [100; 256];
        let errors = |change: fn(usize, usize) -> bool, size| {
            let b: [u8; 256] = std::array::from_fn(|i| 100 + 3 * u8::from(change(i % 16, i / 16)));
            let squares = squares(block(&a), block(&b), size);
            (squares as f32, visible_squares(block(&a), block(&b), size))
        };
        for (size, count) in [
            ((16, 16), 256.0),
            ((8, 16), 128.0),
            ((8, 8), 64.0),
            ((4, 4), 16.0),
        ] {
            let all = 9.0 * count;
            let (squares, visible) = errors(|_, _| true, size);
            assert_eq!(squares, all);
            assert!((visible / all - 1.0).abs() < 1e-3);
            // Here every other sample is off, and every other group of 2x2. The average of all
            // is half as large.
            let share = |change| errors(change, size).1 / all;
            let by_sample = share(|x, y| (x + y) % 2 == 0);
            assert!((by_sample - (0.2 / 2.0 + 0.5 / 4.0 + 0.3 / 4.0)).abs() < 1e-3);
            let by_four = share(|x, y| (x / 2 + y / 2) % 2 == 0);
            assert!((by_four - (0.2 / 2.0 + 0.5 / 2.0 + 0.3 / 4.0)).abs() < 1e-3);
        }
    }

    #[test]
    fn many_at_once() {
        let samples = |factor: usize| -> Vec<u8> {
            let samples = (0..256).map(|i| ((i * i * factor) >> 3) as u8);
            samples.collect()
        };
        let (a, b, c) = (samples(37), samples(91), samples(53));
        let predictions: [[u8; 16]; 4] = std::array::from_fn(|y| *block(&b).row(y));
        let costs = [0, 4, 8, 12].map(|x| satd(block(&a), block(&b).from(x, 0), (4, 4)));
        assert_eq!(satd_of_four(block(&a), &predictions), costs);

        let average: Vec<u8> = (b.iter().zip(&c))
            .map(|(&b, &c)| u8::average(b, c))
            .collect();
        for size in [(16, 16), (16, 8), (8, 16), (8, 8), (8, 4), (4, 8), (4, 4)] {
            assert_eq!(
                sad_of_average(block(&a), [block(&b), block(&c)], size),
                sad(block(&a), block(&average), size)
            );
            let (width, height) = size;
            let corners = (0..height).step_by(4);
            let corners = corners.flat_map(|y| (0..width).step_by(4).map(move |x| (x, y)));
            let parts = corners.map(|(x, y)| satd_4x4(block(&a).from(x, y), block(&b).from(x, y)));
            assert_eq!(satd(block(&a), block(&b), size), parts.sum());
        }
    }

    #[test]
    fn bits_of_vectors() {
        assert_eq!([0, 1, -1, 2, 3, -4].map(signed_bits), [1, 3, 3, 5, 5, 7]);
    }
}
