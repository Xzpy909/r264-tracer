//! How expensive a choice is: how far the prediction is off, and how many bits it
//! takes to tell the decoder about it.

use crate::inter::MotionVector;

/// Converts bits to the unit of [`sad`] and [`satd`].
#[derive(Debug, Clone, Copy)]
pub(super) struct Lambda(u32);

impl Lambda {
    /// It doubles with the step size of the quantizer, every 6 steps.
    pub fn new(qp: u8) -> Lambda {
        const SIXTEENTHS: [u32; 6] = [15, 17, 19, 21, 23, 26];
        // 1 at a quantizer of 12 or 13.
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
    // |a + b| + |a - b| is twice the larger one of |a| and |b|.
    let larger = |row: &[i16; 16], i: usize| {
        let (a, b) = (row[2 * i], row[2 * i + 1]);
        a.max(b).max(-a.min(b))
    };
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
            let [a, b] = [a, b].map(|block| Block {
                samples: &block.samples[y * block.stride + x..],
                ..block
            });
            sum += satd_4x4(a, b);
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
            let mut rows = [[0i16; 8]; 8];
            for (i, row) in rows.iter_mut().enumerate() {
                let a = &a.samples[(y + i) * a.stride + x..][..8];
                let b = &b.samples[(y + i) * b.stride + x..][..8];
                for x in 0..8 {
                    row[x] = i16::from(a[x]) - i16::from(b[x]);
                }
            }
            sum += hadamard_8x8(rows);
        }
    }
    sum
}

fn hadamard_8x8(mut rows: [[i16; 8]; 8]) -> u32 {
    for _ in 0..2 {
        for distance in [4, 2, 1] {
            for i in (0..8).filter(|i| i & distance == 0) {
                let (a, b) = (rows[i], rows[i + distance]);
                for x in 0..8 {
                    rows[i][x] = a[x] + b[x];
                    rows[i + distance][x] = a[x] - b[x];
                }
            }
        }
        rows = std::array::from_fn(|y| std::array::from_fn(|x| rows[x][y]));
    }
    let sum: u32 = (rows.as_flattened().iter())
        .map(|value| u32::from(value.unsigned_abs()))
        .sum();
    (sum + 2) / 4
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

    #[test]
    fn bits_of_vectors() {
        assert_eq!([0, 1, -1, 2, 3, -4].map(signed_bits), [1, 3, 3, 5, 5, 7]);
    }
}
