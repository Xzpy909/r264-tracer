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

/// Sum of absolute differences of a block that is 4, 8 or 16 samples wide.
pub(super) fn sad(a: Block, b: Block, (width, height): (usize, usize)) -> u32 {
    match width {
        16 => sad_of_width::<16>(a, b, height),
        8 => sad_of_width::<8>(a, b, height),
        _ => sad_of_width::<4>(a, b, height),
    }
}

fn sad_of_width<const W: usize>(a: Block, b: Block, height: usize) -> u32 {
    let mut sum = 0;
    let rows = (a.samples.chunks(a.stride)).zip(b.samples.chunks(b.stride));
    for (a, b) in rows.take(height) {
        let (Some(a), Some(b)) = (a.first_chunk::<W>(), b.first_chunk::<W>()) else {
            unreachable!("blocks are complete");
        };
        let mut row = 0u16;
        for i in 0..W {
            row += u16::from(a[i].abs_diff(b[i]));
        }
        sum += u32::from(row);
    }
    sum
}

/// Sum of absolute differences after a Hadamard transform of each 4x4 block, which
/// is closer to what the difference costs than [`sad`]. Both numbers must be
/// multiples of 4.
pub(super) fn satd(a: Block, b: Block, (width, height): (usize, usize)) -> u32 {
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
