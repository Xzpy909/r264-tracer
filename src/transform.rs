//! Scaling and inverse transforms (clause 8.5).

use crate::sample::{Sample, qp_offset};
use crate::scaling::{Scale4x4, Scale8x8};

/// The zig-zag scan for 4x4 blocks: raster position of each coefficient
/// (Table 8-13, frame macroblocks).
pub(crate) const ZIGZAG_4X4: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// The same for 8x8 blocks (Table 8-14).
#[rustfmt::skip]
pub(crate) const ZIGZAG_8X8: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// The field scan for 4x4 blocks, which goes down first (Table 8-13).
const FIELD_4X4: [usize; 16] = [0, 4, 1, 8, 12, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];

/// The same for 8x8 blocks (Table 8-14).
#[rustfmt::skip]
const FIELD_8X8: [usize; 64] = [
    0, 8, 16, 1, 9, 24, 32, 17, 2, 25, 40, 48, 56, 33, 10, 3,
    18, 41, 49, 57, 26, 11, 4, 19, 34, 42, 50, 58, 27, 12, 5, 20,
    35, 43, 51, 59, 28, 13, 6, 21, 36, 44, 52, 60, 29, 14, 22, 37,
    45, 53, 61, 30, 7, 15, 38, 46, 54, 62, 23, 31, 39, 47, 55, 63,
];

/// The order in which the levels of a block are coded.
pub(crate) struct Scan {
    pub blocks_4x4: [usize; 16],
    pub blocks_8x8: [usize; 64],
}

impl Scan {
    /// The one for field macroblocks or for frame macroblocks.
    pub fn new(is_field: bool) -> &'static Scan {
        static SCANS: [Scan; 2] = [
            Scan {
                blocks_4x4: ZIGZAG_4X4,
                blocks_8x8: ZIGZAG_8X8,
            },
            Scan {
                blocks_4x4: FIELD_4X4,
                blocks_8x8: FIELD_8X8,
            },
        ];
        &SCANS[usize::from(is_field)]
    }
}

/// `QPC` for a luma `QPY` and a chroma offset (Table 8-15).
pub(crate) fn chroma_qp(qp_y: i8, offset: i8, depth: u8) -> i8 {
    const ABOVE_29: [i8; 22] = [
        29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39, 39, 39,
    ];
    let qp = (qp_y + offset).clamp(-qp_offset(depth), 51);
    match usize::try_from(qp - 30) {
        Ok(i) => ABOVE_29[i],
        Err(_) => qp,
    }
}

/// Keeps a value to the 22 bits that 14-bit video needs. This changes nothing
/// in conforming streams and keeps damaged ones from overflowing later on.
pub(crate) fn limit(value: i32) -> i32 {
    #[cfg(test)]
    note_magnitude(value);
    value.clamp(-1 << 21, (1 << 21) - 1)
}

/// Multiplies a level with a factor, which is in units of 2^-`fraction_bits`,
/// and with 2^`shift`.
pub(crate) fn scale_level(level: i32, scale: i32, shift: u8, fraction_bits: u8) -> i32 {
    #[cfg(test)]
    note_magnitude(level);
    // Even damaged levels have far less than 32 bits, so this has enough.
    let value = i64::from(level) * i64::from(scale);
    limit_wide(if shift >= fraction_bits {
        value << (shift - fraction_bits)
    } else {
        let shift = fraction_bits - shift;
        (value + (1 << (shift - 1))) >> shift
    })
}

/// The same as [`limit`] for a value that may not fit in 32 bits.
fn limit_wide(value: i64) -> i32 {
    let limited = value.clamp(-1 << 21, (1 << 21) - 1) as i32;
    #[cfg(test)]
    note_magnitude(if value == limited.into() {
        limited
    } else {
        i32::MAX
    });
    limited
}

/// Scales the coefficients of a 4x4 block from `first` on and puts them in
/// raster order. `levels` are in scanning order starting at `first`.
pub(crate) fn scale_4x4(
    levels: &[i32],
    first: usize,
    scan: &Scan,
    scale: &Scale4x4,
    qp: u8,
    block: &mut [i32; 16],
) {
    let scale = &scale[usize::from(qp % 6)];
    for (&level, &at) in levels.iter().zip(&scan.blocks_4x4[first..]) {
        if level != 0 {
            block[at] = scale_level(level, scale[at], qp / 6, 4);
        }
    }
}

/// Scales the coefficients of an 8x8 block and puts them in raster order.
pub(crate) fn scale_8x8(
    levels: &[i32],
    scan: &Scan,
    scale: &Scale8x8,
    qp: u8,
    block: &mut [i32; 64],
) {
    let scale = &scale[usize::from(qp % 6)];
    for (&level, &at) in levels.iter().zip(&scan.blocks_8x8) {
        if level != 0 {
            block[at] = scale_level(level, scale[at], qp / 6, 6);
        }
    }
}

/// Transforms and scales the luma DC coefficients of an Intra_16x16
/// macroblock (clause 8.5.10). `levels` are in scanning order; the result is
/// in raster order of the 4x4 blocks.
pub(crate) fn luma_dc(levels: &[i32; 16], scan: &Scan, scale: &Scale4x4, qp: u8) -> [i32; 16] {
    let mut c = [0; 16];
    for (&level, &at) in levels.iter().zip(&scan.blocks_4x4) {
        c[at] = level;
    }
    raster_luma_dc(c, scale, qp)
}

/// The same for levels that are in raster order already.
pub(crate) fn raster_luma_dc(mut c: [i32; 16], scale: &Scale4x4, qp: u8) -> [i32; 16] {
    (0..4).for_each(|row| hadamard(&mut c, row * 4, 1));
    (0..4).for_each(|column| hadamard(&mut c, column, 4));

    let scale = scale[usize::from(qp % 6)][0];
    c.map(|f| scale_level(f, scale, qp / 6, 6))
}

/// Transforms four DC coefficients from index `at` on in place.
pub(crate) fn hadamard(c: &mut [i32], at: usize, step: usize) {
    let [a, b, d, e] = [0, 1, 2, 3].map(|i| c[at + i * step]);
    let (p, q, s, t) = (a + b, a - b, d + e, d - e);
    c[at] = p + s;
    c[at + step] = p - s;
    c[at + 2 * step] = q - t;
    c[at + 3 * step] = q + t;
}

/// Which DC level of a 4:2:2 chroma component goes to each raster position
/// (8-305).
pub(crate) const CHROMA_DC_SCAN_422: [usize; 8] = [0, 2, 1, 5, 3, 6, 4, 7];

/// Transforms and scales the DC coefficients of a 4:2:0 chroma component
/// (clause 8.5.11).
pub(crate) fn chroma_dc(levels: &[i32; 4], scale: &Scale4x4, qp: u8) -> [i32; 4] {
    let [a, b, c, d] = *levels;
    let scale = scale[usize::from(qp % 6)][0];
    [a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d]
        .map(|f| limit_wide((i64::from(f) * i64::from(scale)) << (qp / 6) >> 5))
}

/// The same for 4:2:2, where the result is in raster order of two blocks in a
/// row and four in a column. `qp` is that of the other coefficients.
pub(crate) fn chroma_dc_422(levels: &[i32; 8], scale: &Scale4x4, qp: u8) -> [i32; 8] {
    let mut c = CHROMA_DC_SCAN_422.map(|at| levels[at]);
    for row in c.chunks_exact_mut(2) {
        let [a, b] = [row[0], row[1]];
        (row[0], row[1]) = (a + b, a - b);
    }
    (0..2).for_each(|column| hadamard(&mut c, column, 2));

    let qp = qp + 3;
    let scale = scale[usize::from(qp % 6)][0];
    c.map(|f| scale_level(f, scale, qp / 6, 6))
}

/// Inverse 4x4 transform (clause 8.5.12.2), added to the prediction that is
/// already in `plane` at `at`.
pub(crate) fn add_residual_4x4<S: Sample>(
    block: &mut [i32; 16],
    plane: &mut [S],
    at: usize,
    stride: usize,
    depth: u8,
) {
    #[cfg(test)]
    note_magnitude(block.iter().map(|c| c.abs()).sum::<i32>() + 32);
    transform_4x4(block);
    add(block, 4, plane, at, stride, depth);
}

/// Inverse 4x4 transform in place. The result is in units of 1/64.
pub(crate) fn transform_4x4(block: &mut [i32; 16]) {
    if block[1..] == [0; 15] {
        // Common, and the transform would spread it evenly.
        let [dc, ..] = *block;
        block.fill(dc);
        return;
    }
    let mut transform = |at: usize, step: usize| {
        let [a, b, c, d] = [0, 1, 2, 3].map(|i| block[at + i * step]);
        let e = a + c;
        let f = a - c;
        let g = (b >> 1) - d;
        let h = b + (d >> 1);
        block[at] = e + h;
        block[at + step] = f + g;
        block[at + 2 * step] = f - g;
        block[at + 3 * step] = e - h;
    };
    (0..4).for_each(|row| transform(row * 4, 1));
    (0..4).for_each(|column| transform(column, 4));
}

/// Inverse 8x8 transform (clause 8.5.13.2), added to the prediction.
pub(crate) fn add_residual_8x8<S: Sample>(
    block: &mut [i32; 64],
    plane: &mut [S],
    at: usize,
    stride: usize,
    depth: u8,
) {
    #[cfg(test)]
    note_magnitude(block.iter().map(|c| c.abs()).sum::<i32>() * 3 + 32);
    transform_8x8(block);
    add(block, 8, plane, at, stride, depth);
}

/// Inverse 8x8 transform in place. The result is in units of 1/64.
pub(crate) fn transform_8x8(block: &mut [i32; 64]) {
    let mut transform = |at: usize, step: usize| {
        let d: [i32; 8] = std::array::from_fn(|i| block[at + i * step]);
        let e = [
            d[0] + d[4],
            d[5] - d[3] - d[7] - (d[7] >> 1),
            d[0] - d[4],
            d[1] + d[7] - d[3] - (d[3] >> 1),
            (d[2] >> 1) - d[6],
            d[7] - d[1] + d[5] + (d[5] >> 1),
            d[2] + (d[6] >> 1),
            d[3] + d[5] + d[1] + (d[1] >> 1),
        ];
        let even = [e[0] + e[6], e[2] + e[4], e[2] - e[4], e[0] - e[6]];
        let odd = [
            e[7] - (e[1] >> 2),
            (e[3] >> 2) - e[5],
            e[3] + (e[5] >> 2),
            e[1] + (e[7] >> 2),
        ];
        for i in 0..4 {
            block[at + i * step] = even[i] + odd[i];
            block[at + (7 - i) * step] = even[i] - odd[i];
        }
    };
    (0..8).for_each(|row| transform(row * 8, 1));
    (0..8).for_each(|column| transform(column, 8));
}

/// Puts levels in raster order without scaling them. This is for lossless
/// macroblocks, whose levels are differences of samples. `levels` are in
/// scanning order starting at `first`, and `stride` is that of `block`.
pub(crate) fn place_levels(
    levels: &[i32],
    first: usize,
    scan: &[usize],
    width: usize,
    block: &mut [i32],
    stride: usize,
) {
    for (&level, &at) in levels.iter().zip(&scan[first..]) {
        block[at / width * stride + at % width] = limit(level);
    }
}

/// The direction in which the differences of a lossless block add up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Direction {
    Vertical,
    Horizontal,
}

/// Adds the differences of a lossless block of the given width to the
/// prediction. If it was predicted in a direction, each of them is the
/// difference from the sample before it (clause 8.5.15).
pub(crate) fn add_lossless<S: Sample>(
    block: &mut [i32],
    width: usize,
    direction: Option<Direction>,
    plane: &mut [S],
    at: usize,
    stride: usize,
    depth: u8,
) {
    match direction {
        None => {}
        Some(Direction::Vertical) => {
            for i in width..block.len() {
                block[i] += block[i - width];
            }
        }
        Some(Direction::Horizontal) => {
            for row in block.chunks_exact_mut(width) {
                for x in 1..width {
                    row[x] += row[x - 1];
                }
            }
        }
    }
    for (row, differences) in block.chunks_exact(width).enumerate() {
        let start = at + row * stride;
        for (sample, &difference) in plane[start..start + width].iter_mut().zip(differences) {
            let value = Into::<i32>::into(*sample) + difference;
            *sample = S::clip(value, depth);
            // Conforming streams do not need the limits.
            #[cfg(test)]
            if Into::<i32>::into(*sample) != value {
                note_magnitude(i32::MAX);
            }
        }
    }
}

/// Adds a transformed block of the given width to the prediction.
fn add<S: Sample>(
    block: &[i32],
    width: usize,
    plane: &mut [S],
    at: usize,
    stride: usize,
    depth: u8,
) {
    for (row, residual) in block.chunks_exact(width).enumerate() {
        let start = at + row * stride;
        for (sample, &r) in plane[start..start + width].iter_mut().zip(residual) {
            let value: i32 = (*sample).into();
            *sample = S::clip(value + ((r + 32) >> 6), depth);
        }
    }
}

#[cfg(test)]
thread_local! {
    /// The largest magnitude that levels or a residual may reach on the way.
    /// Conforming streams keep to 8 bits more than samples have. Beyond that,
    /// other decoders do not all do the same.
    pub(crate) static LARGEST_MAGNITUDE: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn note_magnitude(value: i32) {
    LARGEST_MAGNITUDE.set(LARGEST_MAGNITUDE.get().max(value.saturating_abs()));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_only_block_is_flat() {
        let mut plane = [100u8; 16];
        let mut block = [0; 16];
        block[0] = 64 * 5;
        add_residual_4x4(&mut block, &mut plane, 0, 4, 8);
        assert_eq!(plane, [105; 16]);
    }

    #[test]
    fn extreme_levels_do_not_overflow() {
        let scan = Scan::new(false);
        for level in [-1 << 24, 1 << 24] {
            for qp in 0..=87 {
                let mut block = [0; 16];
                scale_4x4(&[level; 16], 0, scan, &[[255 * 29; 16]; 6], qp, &mut block);
                add_residual_4x4(&mut block, &mut [0u16; 16], 0, 4, 14);
                let mut block = [0; 64];
                scale_8x8(&[level; 64], scan, &[[255 * 58; 64]; 6], qp, &mut block);
                add_residual_8x8(&mut block, &mut [0u16; 64], 0, 8, 14);
                luma_dc(&[level; 16], scan, &[[255 * 29; 16]; 6], qp);
                chroma_dc(&[level; 4], &[[255 * 29; 16]; 6], qp);
                chroma_dc_422(&[level; 8], &[[255 * 29; 16]; 6], qp);
            }
        }
    }

    #[test]
    fn lossless_differences_add_up() {
        let expected = [
            (None, [11, 12, 13, 14]),
            (Some(Direction::Vertical), [11, 12, 14, 16]),
            (Some(Direction::Horizontal), [11, 13, 13, 17]),
        ];
        for (direction, expected) in expected {
            let mut plane = [10u8; 4];
            add_lossless(&mut [1, 2, 3, 4], 2, direction, &mut plane, 0, 2, 8);
            assert_eq!(plane, expected);
        }
    }

    #[test]
    fn chroma_qp_table() {
        assert_eq!(chroma_qp(29, 0, 8), 29);
        assert_eq!(chroma_qp(30, 0, 8), 29);
        assert_eq!(chroma_qp(51, 0, 8), 39);
        assert_eq!(chroma_qp(51, 12, 8), 39);
        assert_eq!(chroma_qp(3, -12, 8), 0);
        assert_eq!(chroma_qp(-12, 5, 10), -7);
        assert_eq!(chroma_qp(-12, -5, 10), -12);
    }
}
