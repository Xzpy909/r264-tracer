//! Scaling and inverse transforms (clause 8.5).

use crate::scaling::{Scale4x4, Scale8x8};

/// The zig-zag scan for 4x4 blocks: raster position of each coefficient
/// (Table 8-2, frame macroblocks).
pub(crate) const ZIGZAG_4X4: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// The same for 8x8 blocks (Table 8-14).
#[rustfmt::skip]
pub(crate) const ZIGZAG_8X8: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// `QPC` for a luma `QPY` and a chroma offset (Table 8-15).
pub(crate) fn chroma_qp(qp_y: u8, offset: i8) -> u8 {
    const ABOVE_29: [u8; 22] = [
        29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39, 39, 39,
    ];
    let qp = (i32::from(qp_y) + i32::from(offset)).clamp(0, 51) as u8;
    match qp.checked_sub(30) {
        Some(i) => ABOVE_29[usize::from(i)],
        None => qp,
    }
}

/// Keeps a value to 16 bits. This changes nothing in conforming streams and
/// keeps damaged ones from overflowing later on.
fn to_16_bits(value: i32) -> i32 {
    let clamped = value.clamp(i16::MIN.into(), i16::MAX.into());
    #[cfg(test)]
    if clamped != value {
        LARGE_RESIDUAL.set(true);
    }
    clamped
}

/// Multiplies a level with a factor, which is in units of 2^-`fraction_bits`,
/// and with 2^`shift`.
fn scale_level(level: i32, scale: i32, shift: u8, fraction_bits: u8) -> i32 {
    let value = to_16_bits(level) * scale;
    to_16_bits(if shift >= fraction_bits {
        to_16_bits(value) << (shift - fraction_bits)
    } else {
        let shift = fraction_bits - shift;
        (value + (1 << (shift - 1))) >> shift
    })
}

/// Scales the coefficients of a 4x4 block from `first` on and puts them in
/// raster order. `levels` are in scanning order starting at `first`.
pub(crate) fn scale_4x4(
    levels: &[i32],
    first: usize,
    scale: &Scale4x4,
    qp: u8,
    block: &mut [i32; 16],
) {
    let scale = &scale[usize::from(qp % 6)];
    for (&level, &at) in levels.iter().zip(&ZIGZAG_4X4[first..]) {
        if level != 0 {
            block[at] = scale_level(level, scale[at], qp / 6, 4);
        }
    }
}

/// Scales the coefficients of an 8x8 block and puts them in raster order.
pub(crate) fn scale_8x8(levels: &[i32], scale: &Scale8x8, qp: u8, block: &mut [i32; 64]) {
    let scale = &scale[usize::from(qp % 6)];
    for (&level, &at) in levels.iter().zip(&ZIGZAG_8X8) {
        if level != 0 {
            block[at] = scale_level(level, scale[at], qp / 6, 6);
        }
    }
}

/// Transforms and scales the luma DC coefficients of an Intra_16x16
/// macroblock (clause 8.5.10). `levels` are in scanning order; the result is
/// in raster order of the 4x4 blocks.
pub(crate) fn luma_dc(levels: &[i32; 16], scale: &Scale4x4, qp: u8) -> [i32; 16] {
    let mut c = [0; 16];
    for (&level, &at) in levels.iter().zip(&ZIGZAG_4X4) {
        c[at] = level;
    }
    let mut hadamard = |at: usize, step: usize| {
        let [a, b, d, e] = [0, 1, 2, 3].map(|i| c[at + i * step]);
        let (p, q, s, t) = (a + b, a - b, d + e, d - e);
        c[at] = p + s;
        c[at + step] = p - s;
        c[at + 2 * step] = q - t;
        c[at + 3 * step] = q + t;
    };
    (0..4).for_each(|row| hadamard(row * 4, 1));
    (0..4).for_each(|column| hadamard(column, 4));

    let scale = scale[usize::from(qp % 6)][0];
    c.map(|f| scale_level(f, scale, qp / 6, 6))
}

/// Transforms and scales the DC coefficients of a 4:2:0 chroma component
/// (clause 8.5.11).
pub(crate) fn chroma_dc(levels: &[i32; 4], scale: &Scale4x4, qp: u8) -> [i32; 4] {
    let [a, b, c, d] = *levels;
    let scale = scale[usize::from(qp % 6)][0];
    [a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d].map(|f| {
        let value = i64::from(to_16_bits(f) * scale) << (qp / 6) >> 5;
        to_16_bits(value.clamp(i32::MIN.into(), i32::MAX.into()) as i32)
    })
}

/// Inverse 4x4 transform (clause 8.5.12.2), added to the prediction that is
/// already in `plane` at `at`.
pub(crate) fn add_residual_4x4(block: &mut [i32; 16], plane: &mut [u8], at: usize, stride: usize) {
    #[cfg(test)]
    if block.iter().map(|c| c.abs()).sum::<i32>() > i32::from(i16::MAX) - 32 {
        LARGE_RESIDUAL.set(true);
    }
    if block[1..] == [0; 15] {
        // Common, and the transform would spread it evenly.
        let [dc, ..] = *block;
        block.fill(dc);
        return add(block, 4, plane, at, stride);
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
    add(block, 4, plane, at, stride);
}

/// Inverse 8x8 transform (clause 8.5.13.2), added to the prediction.
pub(crate) fn add_residual_8x8(block: &mut [i32; 64], plane: &mut [u8], at: usize, stride: usize) {
    #[cfg(test)]
    if block.iter().map(|c| c.abs()).sum::<i32>() * 3 > i32::from(i16::MAX) - 32 {
        LARGE_RESIDUAL.set(true);
    }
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
    add(block, 8, plane, at, stride);
}

/// Adds a transformed block of the given width to the prediction.
fn add(block: &[i32], width: usize, plane: &mut [u8], at: usize, stride: usize) {
    for (row, residual) in block.chunks_exact(width).enumerate() {
        let start = at + row * stride;
        for (sample, &r) in plane[start..start + width].iter_mut().zip(residual) {
            *sample = (i32::from(*sample) + ((r + 32) >> 6)).clamp(0, 255) as u8;
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Set when levels or a residual may not fit in 16 bits on the way, which
    /// conforming streams rule out and other decoders do not handle alike.
    pub(crate) static LARGE_RESIDUAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_only_block_is_flat() {
        let mut plane = [100u8; 16];
        let mut block = [0; 16];
        block[0] = 64 * 5;
        add_residual_4x4(&mut block, &mut plane, 0, 4);
        assert_eq!(plane, [105; 16]);
    }

    #[test]
    fn extreme_levels_do_not_overflow() {
        for level in [i32::from(i16::MIN) * 3, i32::from(i16::MAX) * 3] {
            for qp in 0..=51 {
                let mut block = [0; 16];
                scale_4x4(&[level; 16], 0, &[[255 * 29; 16]; 6], qp, &mut block);
                add_residual_4x4(&mut block, &mut [0; 16], 0, 4);
                let mut block = [0; 64];
                scale_8x8(&[level; 64], &[[255 * 58; 64]; 6], qp, &mut block);
                add_residual_8x8(&mut block, &mut [0; 64], 0, 8);
                luma_dc(&[level; 16], &[[255 * 29; 16]; 6], qp);
                chroma_dc(&[level; 4], &[[255 * 29; 16]; 6], qp);
            }
        }
    }

    #[test]
    fn chroma_qp_table() {
        assert_eq!(chroma_qp(29, 0), 29);
        assert_eq!(chroma_qp(30, 0), 29);
        assert_eq!(chroma_qp(51, 0), 39);
        assert_eq!(chroma_qp(51, 12), 39);
        assert_eq!(chroma_qp(3, -12), 0);
    }
}
