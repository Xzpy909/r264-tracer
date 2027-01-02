//! Transforms. The standard only defines the way back (clause 8.5), and the forward
//! transforms are its reverse.
//!
//! Most of them are for 8x8 samples at once, either as one block or as four of 4x4. All
//! their values have 16 bits, and each step does the same to many of them. That way the
//! compiler can use vector instructions.

use super::cost::Block;
use crate::transform::{add_residual_4x4, add_residual_8x8};

/// Differences of 8x8 samples in rows, or what the transforms make of them. See
/// [`place_4x4`] and [`place_8x8`] for where the coefficients are.
pub(super) type Values = [i16; 64];

/// Where a coefficient of a 4x4 block is, given the number of the block in decoding order
/// and the raster position in it.
pub(super) const fn place_4x4(block: usize, at: usize) -> usize {
    at % 4 * 16 + block / 2 * 8 + at / 4 * 2 + block % 2
}

/// The same for an 8x8 block.
pub(super) const fn place_8x8(at: usize) -> usize {
    at % 8 * 8 + at / 8
}

/// Puts the second half between the values of the first one. In other words, the highest
/// of the six bits of each index becomes the lowest. Three times this swaps rows and
/// columns.
#[inline(always)]
fn interleave(from: &Values, to: &mut Values) {
    for i in 0..32 {
        to[2 * i] = from[i];
        to[2 * i + 1] = from[32 + i];
    }
}

/// The same twice.
#[inline(never)]
fn interleave_quarters(from: &Values, to: &mut Values) {
    for i in 0..16 {
        to[4 * i] = from[i];
        to[4 * i + 1] = from[16 + i];
        to[4 * i + 2] = from[32 + i];
        to[4 * i + 3] = from[48 + i];
    }
}

/// Swaps rows and columns.
#[inline(never)]
pub(super) fn transpose(from: &Values, to: &mut Values) {
    let mut first = [0; 64];
    let mut second = [0; 64];
    interleave(from, &mut first);
    interleave(&first, &mut second);
    interleave(&second, to);
}

/// The difference between two blocks of 8x8 samples.
#[inline(never)]
pub(super) fn difference(source: Block, prediction: Block, out: &mut Values) {
    for (y, out) in out.chunks_exact_mut(8).enumerate() {
        let (a, b) = (source.row::<8>(y), prediction.row::<8>(y));
        let out: &mut [i16; 8] = out.try_into().expect("a whole row");
        for x in 0..8 {
            out[x] = i16::from(a[x]) - i16::from(b[x]);
        }
    }
}

/// The forward transform of four values.
#[inline(always)]
fn forward_4([a, b, c, d]: [i16; 4]) -> [i16; 4] {
    let (sum, sum_inner) = (a + d, b + c);
    let (difference, difference_inner) = (a - d, b - c);
    [
        sum + sum_inner,
        2 * difference + difference_inner,
        sum - sum_inner,
        difference - 2 * difference_inner,
    ]
}

/// The reverse, which is clause 8.5.12.2.
#[inline(always)]
fn inverse_4([a, b, c, d]: [i16; 4]) -> [i16; 4] {
    let (e, f) = (a + c, a - c);
    let (g, h) = ((b >> 1) - d, b + (d >> 1));
    [e + h, f + g, f - g, e - h]
}

/// Transforms the columns of four 4x4 blocks.
#[inline(always)]
fn columns_4x4(values: &Values, step: fn([i16; 4]) -> [i16; 4], out: &mut Values) {
    for first in [0, 32] {
        for x in first..first + 8 {
            let value = |y: usize| values[y * 8 + x];
            let results = step([value(0), value(1), value(2), value(3)]);
            for y in 0..4 {
                out[y * 8 + x] = results[y];
            }
        }
    }
}

/// The same for their rows, where coefficients are at [`place_4x4`].
#[inline(always)]
fn rows_4x4(values: &Values, step: fn([i16; 4]) -> [i16; 4], out: &mut Values) {
    for i in 0..16 {
        let value = |x: usize| values[x * 16 + i];
        let results = step([value(0), value(1), value(2), value(3)]);
        for x in 0..4 {
            out[x * 16 + i] = results[x];
        }
    }
}

/// The forward transform of four 4x4 blocks.
#[inline(never)]
fn forward_4x4(differences: &Values, out: &mut Values) {
    let mut values = [0; 64];
    let mut half = [0; 64];
    let mut turned = [0; 64];
    columns_4x4(differences, forward_4, &mut values);
    interleave_quarters(&values, &mut half);
    interleave_quarters(&half, &mut turned);
    rows_4x4(&turned, forward_4, out);
}

#[inline(never)]
fn inverse_4x4(coefficients: &Values, out: &mut Values) {
    let mut values = [0; 64];
    let mut turned = [0; 64];
    rows_4x4(coefficients, inverse_4, &mut values);
    interleave_quarters(&values, &mut turned);
    columns_4x4(&turned, inverse_4, out);
}

/// Transforms the columns of an 8x8 block.
#[inline(always)]
fn columns_8x8(values: &Values, step: fn([i16; 8]) -> [i16; 8], out: &mut Values) {
    for x in 0..8 {
        let value = |y: usize| values[y * 8 + x];
        let results = step([
            value(0),
            value(1),
            value(2),
            value(3),
            value(4),
            value(5),
            value(6),
            value(7),
        ]);
        for y in 0..8 {
            out[y * 8 + x] = results[y];
        }
    }
}

/// The forward transform of eight values.
#[inline(always)]
fn forward_8(d: [i16; 8]) -> [i16; 8] {
    let sums = [d[0] + d[7], d[1] + d[6], d[2] + d[5], d[3] + d[4]];
    let even = [
        sums[0] + sums[3],
        sums[1] + sums[2],
        sums[0] - sums[3],
        sums[1] - sums[2],
    ];
    let [p, q, r, s] = [d[0] - d[7], d[1] - d[6], d[2] - d[5], d[3] - d[4]];
    let odd = [
        q + r + p + (p >> 1),
        p - s - r - (r >> 1),
        p + s - q - (q >> 1),
        q - r + s + (s >> 1),
    ];
    [
        even[0] + even[1],
        odd[0] + (odd[3] >> 2),
        even[2] + (even[3] >> 1),
        odd[1] + (odd[2] >> 2),
        even[0] - even[1],
        odd[2] - (odd[1] >> 2),
        (even[2] >> 1) - even[3],
        (odd[0] >> 2) - odd[3],
    ]
}

/// The reverse, which is clause 8.5.13.2.
#[inline(always)]
fn inverse_8(d: [i16; 8]) -> [i16; 8] {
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
    [
        even[0] + odd[0],
        even[1] + odd[1],
        even[2] + odd[2],
        even[3] + odd[3],
        even[3] - odd[3],
        even[2] - odd[2],
        even[1] - odd[1],
        even[0] - odd[0],
    ]
}

/// The forward transform of an 8x8 block.
#[inline(never)]
fn forward_8x8(differences: &Values, out: &mut Values) {
    let mut values = [0; 64];
    let mut turned = [0; 64];
    columns_8x8(differences, forward_8, &mut values);
    transpose(&values, &mut turned);
    columns_8x8(&turned, forward_8, out);
}

/// Transforms the difference between 8x8 samples and their prediction, either as one block
/// or as four.
pub(super) fn forward(source: Block, prediction: Block, is_8x8: bool, out: &mut Values) {
    let mut differences = [0; 64];
    difference(source, prediction, &mut differences);
    match is_8x8 {
        true => forward_8x8(&differences, out),
        false => forward_4x4(&differences, out),
    }
}

/// The same for a single 4x4 block, with the coefficients in raster order.
pub(super) fn forward_single(source: Block, prediction: Block) -> [i32; 16] {
    let mut block = [0; 16];
    for (y, row) in block.chunks_exact_mut(4).enumerate() {
        let (a, b) = (source.row::<4>(y), prediction.row::<4>(y));
        let differences = [0, 1, 2, 3].map(|x| i16::from(a[x]) - i16::from(b[x]));
        row.copy_from_slice(&forward_4(differences));
    }
    for x in 0..4 {
        let results = forward_4([0, 4, 8, 12].map(|y| block[y + x]));
        for (y, result) in [0, 4, 8, 12].into_iter().zip(results) {
            block[y + x] = result;
        }
    }
    block.map(i32::from)
}

#[inline(never)]
fn inverse_8x8(coefficients: &Values, out: &mut Values) {
    let mut values = [0; 64];
    let mut turned = [0; 64];
    columns_8x8(coefficients, inverse_8, &mut values);
    transpose(&values, &mut turned);
    columns_8x8(&turned, inverse_8, out);
}

/// Whether an inverse transform can do with 16 bits. `gain` is how much all steps together
/// can add up at most.
#[inline(never)]
fn fits(coefficients: &Values, gain: i32) -> bool {
    let mut sum = 0;
    for &value in coefficients {
        sum += i32::from(value).abs();
    }
    sum * gain + 32 <= i16::MAX.into()
}

/// Adds the result of an inverse transform to samples.
#[inline(never)]
fn add(residual: &Values, samples: &mut [u8], stride: usize) {
    for (row, residual) in samples.chunks_mut(stride).zip(residual.chunks_exact(8)) {
        let row: &mut [u8; 8] = row.first_chunk_mut().expect("blocks are complete");
        let residual: &[i16; 8] = residual.try_into().expect("a whole row");
        for x in 0..8 {
            row[x] = (i16::from(row[x]) + ((residual[x] + 32) >> 6)).clamp(0, 255) as u8;
        }
    }
}

/// Transforms the coefficients of an 8x8 block or of four 4x4 blocks back and adds the
/// result to the prediction, as decoders do it.
pub(super) fn restore(coefficients: &Values, is_8x8: bool, samples: &mut [u8], stride: usize) {
    let (gain, inverse): (_, fn(&Values, &mut Values)) = match is_8x8 {
        true => (3, inverse_8x8),
        false => (1, inverse_4x4),
    };
    if fits(coefficients, gain) {
        let mut residual = [0; 64];
        inverse(coefficients, &mut residual);
        return add(&residual, samples, stride);
    }
    let value = |place: usize| i32::from(coefficients[place]);
    if is_8x8 {
        let mut values = std::array::from_fn(|at| value(place_8x8(at)));
        return add_residual_8x8(&mut values, samples, 0, stride, 8);
    }
    for block in 0..4 {
        let mut values = std::array::from_fn(|at| value(place_4x4(block, at)));
        let at = block / 2 * 4 * stride + block % 2 * 4;
        add_residual_4x4(&mut values, samples, at, stride, 8);
    }
}
