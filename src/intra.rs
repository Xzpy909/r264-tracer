//! Intra prediction (clause 8.3).
//!
//! Each function predicts one block in place from the samples around it,
//! which have been decoded but not deblocked yet.

use crate::error::{Error, Result};
use crate::sample::{Sample, grey};

const UNAVAILABLE: Error = Error::Invalid("intra prediction from unavailable samples");

/// Number of samples around an 8x8 block: 8 on the left, the corner, and 16
/// above. 4x4 blocks use half as many.
const EDGE: usize = 25;

/// Which neighbouring samples a block can be predicted from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Available {
    pub left: bool,
    pub top: bool,
    pub top_left: bool,
}

/// A block's place in its plane: the index of its top-left sample.
pub(crate) struct Target<'a, S> {
    pub plane: &'a mut [S],
    pub at: usize,
    pub stride: usize,
    /// Bits per sample.
    pub depth: u8,
}

impl<S: Sample> Target<'_, S> {
    fn left(&self, y: usize) -> i32 {
        self.plane[self.at + y * self.stride - 1].into()
    }

    fn top(&self, x: usize) -> i32 {
        self.plane[self.at - self.stride + x].into()
    }

    fn top_left(&self) -> i32 {
        self.plane[self.at - self.stride - 1].into()
    }

    /// Collects the samples around a block of `n` by `n` in one line: from the
    /// bottom left over the corner, at index `n`, to the top right. The ones
    /// above and to the right are replaced if they cannot be used. Others that
    /// are not available stay as they are.
    fn edge(&self, n: usize, available: Available, top_right: bool, edge: &mut [i32; EDGE]) {
        if available.left {
            for y in 0..n {
                edge[n - 1 - y] = self.left(y);
            }
        }
        if available.top_left {
            edge[n] = self.top_left();
        }
        if available.top {
            for x in 0..2 * n {
                let x_used = if top_right { x } else { x.min(n - 1) };
                edge[n + 1 + x] = self.top(x_used);
            }
        }
    }

    fn row(&mut self, y: usize, x: usize, len: usize) -> &mut [S] {
        let start = self.at + y * self.stride + x;
        &mut self.plane[start..start + len]
    }

    fn fill(&mut self, x: usize, y: usize, size: usize, value: i32) {
        for row in y..y + size {
            self.row(row, x, size).fill(S::truncate(value));
        }
    }

    /// Copies the row above into every row.
    fn vertical(&mut self, width: usize, height: usize) {
        let above = self.at - self.stride;
        for y in 0..height {
            let to = self.at + y * self.stride;
            self.plane.copy_within(above..above + width, to);
        }
    }

    /// Extends the column on the left into every column.
    fn horizontal(&mut self, width: usize, height: usize) {
        for y in 0..height {
            let value = S::truncate(self.left(y));
            self.row(y, 0, width).fill(value);
        }
    }

    /// Plane prediction for luma and chroma. Each side is 8 or 16 samples long.
    fn planar(&mut self, width: usize, height: usize) {
        let b = self.slope(width, |x| self.top(x));
        let c = self.slope(height, |y| self.left(y));
        let a = 16 * (self.left(height - 1) + self.top(width - 1));
        let [centre_x, centre_y] = [width, height].map(|size| size as i32 / 2 - 1);
        let depth = self.depth;
        for y in 0..height {
            let start = a + c * (y as i32 - centre_y) - b * centre_x + 16;
            for (x, sample) in self.row(y, 0, width).iter_mut().enumerate() {
                *sample = S::clip((start + b * x as i32) >> 5, depth);
            }
        }
    }

    /// How much the samples along one side rise, for plane prediction.
    fn slope(&self, size: usize, sample: impl Fn(usize) -> i32) -> i32 {
        let half = size / 2;
        let mut sum = 0;
        for i in 1..=half {
            // The sample at index -1 is the corner for both directions.
            let near = match half - i {
                0 => self.top_left(),
                n => sample(n - 1),
            };
            sum += i as i32 * (sample(half - 1 + i) - near);
        }
        let factor = if size == 8 { 34 } else { 5 };
        (factor * sum + 32) >> 6
    }
}

/// Whether an Intra_4x4 or Intra_8x8 mode has the samples it needs.
fn is_allowed(mode: u8, available: Available) -> bool {
    match mode {
        0 | 3 | 7 => available.top,
        1 | 8 => available.left,
        2 => true,
        _ => available.left && available.top && available.top_left,
    }
}

/// Intra_4x4 prediction (clause 8.3.1.2). `top_right` tells whether the four
/// samples above and to the right can be used.
pub(crate) fn predict_4x4<S: Sample>(
    target: &mut Target<S>,
    mode: u8,
    available: Available,
    top_right: bool,
) -> Result<()> {
    if !is_allowed(mode, available) {
        return Err(UNAVAILABLE);
    }
    match mode {
        0 => {
            target.vertical(4, 4);
            return Ok(());
        }
        1 => {
            target.horizontal(4, 4);
            return Ok(());
        }
        2 => {
            let value = dc(target, 0, 0, 4, available.left, available.top);
            target.fill(0, 0, 4, value);
            return Ok(());
        }
        _ => {}
    }

    let mut edge = [0; EDGE];
    target.edge(4, available, top_right, &mut edge);
    directional(target, 4, mode, &edge);
    Ok(())
}

/// Intra_8x8 prediction (clause 8.3.2.2). `top_right` tells whether the eight
/// samples above and to the right can be used.
pub(crate) fn predict_8x8<S: Sample>(
    target: &mut Target<S>,
    mode: u8,
    available: Available,
    top_right: bool,
) -> Result<()> {
    if !is_allowed(mode, available) {
        return Err(UNAVAILABLE);
    }
    let mut samples = [0; EDGE];
    target.edge(8, available, top_right, &mut samples);

    // They are smoothed first. A sample without a neighbour on one side
    // counts as that neighbour itself.
    let exists = |i: usize| match i {
        0..8 => available.left,
        8 => available.top_left,
        _ => i < EDGE && available.top,
    };
    let mut edge = [0; EDGE];
    for i in (0..EDGE).filter(|&i| exists(i)) {
        let side = |j: usize| samples[if exists(j) { j } else { i }];
        let before = if i > 0 { side(i - 1) } else { samples[i] };
        edge[i] = (before + 2 * samples[i] + side(i + 1) + 2) >> 2;
    }

    match mode {
        0 => {
            for y in 0..8 {
                for (sample, &e) in target.row(y, 0, 8).iter_mut().zip(&edge[9..]) {
                    *sample = S::truncate(e);
                }
            }
        }
        1 => {
            for y in 0..8 {
                target.row(y, 0, 8).fill(S::truncate(edge[7 - y]));
            }
        }
        2 => {
            let left = edge[..8].iter().sum::<i32>();
            let top = edge[9..17].iter().sum::<i32>();
            let value = match (available.left, available.top) {
                (true, true) => (left + top + 8) >> 4,
                // The other one is zero.
                (true, false) | (false, true) => (left + top + 4) >> 3,
                (false, false) => grey(target.depth).into(),
            };
            target.fill(0, 0, 8, value);
        }
        _ => directional(target, 8, mode, &edge),
    }
    Ok(())
}

/// The modes from 3 on, for blocks of `n` by `n` samples. `e` is an edge as
/// [`Target::edge`] makes it.
fn directional<S: Sample>(target: &mut Target<S>, n: usize, mode: u8, e: &[i32; EDGE]) {
    let avg2 = |i: usize| (e[i] + e[i + 1] + 1) >> 1;
    // Centred on `i`; the samples past either end repeat the last one.
    let avg3 = |i: usize| (e[i.saturating_sub(1)] + 2 * e[i] + e[(i + 1).min(3 * n)] + 2) >> 2;

    for y in 0..n {
        for x in 0..n {
            let value = match mode {
                // Diagonal down left
                3 => avg3(n + 2 + x + y),
                // Diagonal down right
                4 => avg3(n + x - y),
                // Vertical right
                5 => match (2 * x + 1).checked_sub(y) {
                    Some(z) if z % 2 == 1 => avg2(n + x - y / 2),
                    Some(0) => avg3(n),
                    Some(_) => avg3(n + x - y / 2),
                    None => avg3(n + 1 + 2 * x - y),
                },
                // Horizontal down
                6 => match (2 * y + 1).checked_sub(x) {
                    Some(z) if z % 2 == 1 => avg2(n - 1 + x / 2 - y),
                    Some(0) => avg3(n),
                    Some(_) => avg3(n + x / 2 - y),
                    None => avg3(n - 1 + x - 2 * y),
                },
                // Vertical left
                7 if y % 2 == 0 => avg2(n + 1 + x + y / 2),
                7 => avg3(n + 2 + x + y / 2),
                // Horizontal up
                _ => match x + 2 * y {
                    z if z > 2 * n - 3 => e[0],
                    z if z % 2 == 0 => avg2(n - 2 - z / 2),
                    z => avg3(n - 2 - z / 2),
                },
            };
            target.row(y, x, 1)[0] = S::truncate(value);
        }
    }
}

/// The DC value for the block of `size` at (`x`, `y`) in the target, from the
/// target's left column and top row.
fn dc<S: Sample>(
    target: &Target<S>,
    x: usize,
    y: usize,
    size: usize,
    left: bool,
    top: bool,
) -> i32 {
    let mut sum = 0;
    let mut count = 0;
    if left {
        sum += (y..y + size).map(|y| target.left(y)).sum::<i32>();
        count += size as i32;
    }
    if top {
        sum += (x..x + size).map(|x| target.top(x)).sum::<i32>();
        count += size as i32;
    }
    if count == 0 {
        grey(target.depth).into()
    } else {
        (sum + count / 2) / count
    }
}

/// Intra_16x16 prediction (clause 8.3.3).
pub(crate) fn predict_16x16<S: Sample>(
    target: &mut Target<S>,
    mode: u8,
    available: Available,
) -> Result<()> {
    match mode {
        0 if available.top => target.vertical(16, 16),
        1 if available.left => target.horizontal(16, 16),
        2 => {
            let value = dc(target, 0, 0, 16, available.left, available.top);
            target.fill(0, 0, 16, value);
        }
        3 if available.left && available.top && available.top_left => {
            target.planar(16, 16);
        }
        _ => return Err(UNAVAILABLE),
    }
    Ok(())
}

/// Chroma prediction (clause 8.3.4) of 8 columns and of 8 rows for 4:2:0, or 16
/// for 4:2:2.
///
/// `left` tells for the upper and the lower half whether the samples on the
/// left are available. Between field and frame macroblocks it can be one half.
pub(crate) fn predict_chroma<S: Sample>(
    target: &mut Target<S>,
    height: usize,
    mode: u8,
    available: Available,
    left: [bool; 2],
) -> Result<()> {
    match mode {
        0 => {
            for (x, y) in (0..height).step_by(4).flat_map(|y| [(0, y), (4, y)]) {
                let (left, top) = (left[2 * y / height], available.top);
                // Blocks at one edge only use the other one if they have to.
                let (use_left, use_top) = match (x, y) {
                    (4, 0) if top => (false, true),
                    (0, 4..) if left => (true, false),
                    _ => (left, top),
                };
                let value = dc(target, x, y, 4, use_left, use_top);
                target.fill(x, y, 4, value);
            }
        }
        1 if available.left => target.horizontal(8, height),
        2 if available.top => target.vertical(8, height),
        3 if available.left && available.top && available.top_left => {
            target.planar(8, height);
        }
        _ => return Err(UNAVAILABLE),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: Available = Available {
        left: true,
        top: true,
        top_left: true,
    };

    #[test]
    fn a_flat_surrounding_predicts_a_flat_block() {
        type Predict<'a> = &'a dyn Fn(&mut Target<u8>, u8);
        let check = |(width, height): (usize, usize), modes: u8, predict: Predict| {
            for mode in 0..modes {
                let stride = 2 * width + 1;
                let mut plane = vec![77; stride * (height + 1)];
                for y in 1..=height {
                    plane[y * stride + 1..y * stride + 1 + width].fill(0);
                }
                let mut target = Target {
                    plane: &mut plane,
                    at: stride + 1,
                    stride,
                    depth: 8,
                };
                predict(&mut target, mode);
                assert!(
                    plane.iter().all(|&s| s == 77),
                    "{width}x{height} mode {mode}"
                );
            }
        };
        check((4, 4), 9, &|t, mode| {
            predict_4x4(t, mode, ALL, true).unwrap()
        });
        check((8, 8), 9, &|t, mode| {
            predict_8x8(t, mode, ALL, true).unwrap()
        });
        for height in [8, 16] {
            check((8, height), 4, &|t, mode| {
                predict_chroma(t, height, mode, ALL, [true; 2]).unwrap()
            });
        }
        check((16, 16), 4, &|t, mode| predict_16x16(t, mode, ALL).unwrap());
    }

    #[test]
    fn chroma_dc_with_half_of_the_left_side() {
        // 10 above, 20 beside the upper half and 90 beside the lower one, which
        // cannot be used.
        let mut plane = [0u8; 17 * 9];
        plane[..9].fill(10);
        for y in 1..17 {
            plane[y * 9] = if y <= 8 { 20 } else { 90 };
        }
        let mut target = Target {
            plane: &mut plane,
            at: 10,
            stride: 9,
            depth: 8,
        };
        let available = Available { left: false, ..ALL };
        predict_chroma(&mut target, 16, 0, available, [true, false]).unwrap();
        let blocks = [0, 4, 8, 12].map(|y| [plane[(y + 1) * 9 + 1], plane[(y + 1) * 9 + 5]]);
        assert_eq!(blocks, [[15, 10], [20, 15], [10, 10], [10, 10]]);
    }

    #[test]
    fn missing_neighbours_are_errors() {
        let none = Available {
            left: false,
            top: false,
            top_left: false,
        };
        let mut plane = [0u16; 256];
        let mut target = Target {
            plane: &mut plane,
            at: 0,
            stride: 16,
            depth: 10,
        };
        for mode in 0..9 {
            let result = predict_4x4(&mut target, mode, none, false);
            assert_eq!(result.is_ok(), mode == 2);
            let result = predict_8x8(&mut target, mode, none, false);
            assert_eq!(result.is_ok(), mode == 2);
        }
        for mode in 0..4 {
            assert_eq!(predict_16x16(&mut target, mode, none).is_ok(), mode == 2);
            assert_eq!(
                predict_chroma(&mut target, 8, mode, none, [false; 2]).is_ok(),
                mode == 0
            );
        }
        assert!(plane[..4].iter().all(|&s| s == 512));
    }
}
