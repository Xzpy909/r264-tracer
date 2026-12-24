//! Scaling and inverse transforms (clause 8.5).

/// The zig-zag scan for 4x4 blocks: raster position of each coefficient
/// (Table 8-2, frame macroblocks).
pub(crate) const ZIGZAG_4X4: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// `LevelScale4x4` for each `qP % 6`, in raster order (clause 8.5.9), with
/// flat scaling lists.
const LEVEL_SCALE_4X4: [[i32; 16]; 6] = {
    const NORM_ADJUST: [[i32; 3]; 6] = [
        [10, 16, 13],
        [11, 18, 14],
        [13, 20, 16],
        [14, 23, 18],
        [16, 25, 20],
        [18, 29, 23],
    ];
    const FLAT_WEIGHT: i32 = 16;
    let mut scale = [[0; 16]; 6];
    let mut m = 0;
    while m < 6 {
        let mut i = 0;
        while i < 16 {
            let class = match (i / 4 % 2, i % 2) {
                (0, 0) => 0,
                (1, 1) => 1,
                _ => 2,
            };
            scale[m][i] = FLAT_WEIGHT * NORM_ADJUST[m][class];
            i += 1;
        }
        m += 1;
    }
    scale
};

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

/// Keeps a scaled coefficient to 16 bits. This changes nothing in conforming
/// streams and keeps damaged ones from overflowing later on.
fn to_16_bits(value: i32) -> i32 {
    value.clamp(i16::MIN.into(), i16::MAX.into())
}

/// Scales the coefficients of a 4x4 block from `first` on and puts them in
/// raster order. `levels` are in scanning order starting at `first`.
pub(crate) fn scale_4x4(levels: &[i32], first: usize, qp: u8, block: &mut [i32; 16]) {
    let scale = &LEVEL_SCALE_4X4[usize::from(qp % 6)];
    let shift = qp / 6;
    for (&level, &at) in levels.iter().zip(&ZIGZAG_4X4[first..]) {
        if level != 0 {
            let value = level * scale[at];
            block[at] = to_16_bits(if shift >= 4 {
                value << (shift - 4)
            } else {
                (value + (1 << (3 - shift))) >> (4 - shift)
            });
        }
    }
}

/// Transforms and scales the luma DC coefficients of an Intra_16x16
/// macroblock (clause 8.5.10). `levels` are in scanning order; the result is
/// in raster order of the 4x4 blocks.
pub(crate) fn luma_dc(levels: &[i32; 16], qp: u8) -> [i32; 16] {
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

    let scale = LEVEL_SCALE_4X4[usize::from(qp % 6)][0];
    let shift = qp / 6;
    c.map(|f| {
        to_16_bits(if shift >= 6 {
            (f * scale) << (shift - 6)
        } else {
            (f * scale + (1 << (5 - shift))) >> (6 - shift)
        })
    })
}

/// Transforms and scales the DC coefficients of a 4:2:0 chroma component
/// (clause 8.5.11).
pub(crate) fn chroma_dc(levels: &[i32; 4], qp: u8) -> [i32; 4] {
    let [a, b, c, d] = *levels;
    let scale = LEVEL_SCALE_4X4[usize::from(qp % 6)][0];
    [a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d]
        .map(|f| to_16_bits(((f * scale) << (qp / 6)) >> 5))
}

/// Inverse 4x4 transform (clause 8.5.12.2), added to the prediction that is
/// already in `plane` at `at`.
pub(crate) fn add_residual_4x4(block: &mut [i32; 16], plane: &mut [u8], at: usize, stride: usize) {
    #[cfg(test)]
    if block.iter().map(|c| c.abs()).sum::<i32>() >= i16::MAX.into() {
        LARGE_RESIDUAL.set(true);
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

    for (row, residual) in block.chunks_exact(4).enumerate() {
        let start = at + row * stride;
        for (sample, &r) in plane[start..start + 4].iter_mut().zip(residual) {
            *sample = (i32::from(*sample) + ((r + 32) >> 6)).clamp(0, 255) as u8;
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Set when a residual may not fit in 16 bits on the way, which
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
                scale_4x4(&[level; 16], 0, qp, &mut block);
                add_residual_4x4(&mut block, &mut [0; 16], 0, 4);
                luma_dc(&[level; 16], qp);
                chroma_dc(&[level; 4], qp);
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
