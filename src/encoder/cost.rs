//! How expensive a choice is: how far the prediction is off, and how many bits it
//! takes to tell the decoder about it.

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

/// Samples in rows of `stride`.
#[derive(Clone, Copy)]
pub(super) struct Block<'a> {
    pub samples: &'a [u8],
    pub stride: usize,
}

/// Sum of absolute differences of a 16x16 block.
pub(super) fn sad(a: Block, b: Block) -> u32 {
    let mut sum = 0;
    for (a, b) in (a.samples.chunks(a.stride))
        .zip(b.samples.chunks(b.stride))
        .take(16)
    {
        let (Some(a), Some(b)) = (a.first_chunk::<16>(), b.first_chunk::<16>()) else {
            unreachable!("blocks are complete");
        };
        let mut row = 0u16;
        for i in 0..16 {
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
        assert_eq!(sad(block(&a), block(&b)), 3 * 256);
        // Flat differences only have one coefficient in each block.
        assert_eq!(satd(block(&a), block(&b), (16, 16)), 16 * 24);
        b = a;
        b[17] = 0;
        assert_eq!(sad(block(&b), block(&a)), 10);
        assert_eq!(satd(block(&b), block(&a), (16, 16)), 80);
    }

    #[test]
    fn bits_of_vectors() {
        assert_eq!([0, 1, -1, 2, 3, -4].map(signed_bits), [1, 3, 3, 5, 5, 7]);
    }
}
