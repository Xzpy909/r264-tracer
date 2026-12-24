//! Intra prediction (clause 8.3).
//!
//! Each function predicts one block in place from the samples around it,
//! which have been decoded but not deblocked yet.

use crate::error::{Error, Result};

const UNAVAILABLE: Error = Error::Invalid("intra prediction from unavailable samples");

/// Which neighbouring samples a block can be predicted from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Available {
    pub left: bool,
    pub top: bool,
    pub top_left: bool,
}

/// A block's place in its plane: the index of its top-left sample.
pub(crate) struct Target<'a> {
    pub plane: &'a mut [u8],
    pub at: usize,
    pub stride: usize,
}

impl Target<'_> {
    fn left(&self, y: usize) -> i32 {
        self.plane[self.at + y * self.stride - 1].into()
    }

    fn top(&self, x: usize) -> i32 {
        self.plane[self.at - self.stride + x].into()
    }

    fn top_left(&self) -> i32 {
        self.plane[self.at - self.stride - 1].into()
    }

    fn row(&mut self, y: usize, x: usize, len: usize) -> &mut [u8] {
        let start = self.at + y * self.stride + x;
        &mut self.plane[start..start + len]
    }

    fn fill(&mut self, x: usize, y: usize, size: usize, value: i32) {
        for row in y..y + size {
            self.row(row, x, size).fill(value as u8);
        }
    }

    /// Copies the row above into every row.
    fn vertical(&mut self, size: usize) {
        let above = self.at - self.stride;
        for y in 0..size {
            let to = self.at + y * self.stride;
            self.plane.copy_within(above..above + size, to);
        }
    }

    /// Extends the column on the left into every column.
    fn horizontal(&mut self, size: usize) {
        for y in 0..size {
            let value = self.left(y) as u8;
            self.row(y, 0, size).fill(value);
        }
    }

    /// Plane prediction for 16x16 luma and 8x8 chroma, which differ in the
    /// function that turns the sums into slopes.
    fn planar(&mut self, size: usize, slope: impl Fn(i32) -> i32) {
        let half = size / 2;
        let (mut h, mut v) = (0, 0);
        for i in 1..=half {
            // The sample at index -1 is the corner for both directions.
            let (near_top, near_left) = if i == half {
                (self.top_left(), self.top_left())
            } else {
                (self.top(half - 1 - i), self.left(half - 1 - i))
            };
            h += i as i32 * (self.top(half - 1 + i) - near_top);
            v += i as i32 * (self.left(half - 1 + i) - near_left);
        }
        let (b, c) = (slope(h), slope(v));
        let a = 16 * (self.left(size - 1) + self.top(size - 1));
        let centre = half as i32 - 1;
        for y in 0..size {
            let start = a + c * (y as i32 - centre) - b * centre + 16;
            for (x, sample) in self.row(y, 0, size).iter_mut().enumerate() {
                *sample = ((start + b * x as i32) >> 5).clamp(0, 255) as u8;
            }
        }
    }
}

/// Intra_4x4 prediction (clause 8.3.1.2). `top_right` tells whether the four
/// samples above and to the right can be used.
pub(crate) fn predict_4x4(
    target: &mut Target,
    mode: u8,
    available: Available,
    top_right: bool,
) -> Result<()> {
    let allowed = match mode {
        0 | 3 | 7 => available.top,
        1 | 8 => available.left,
        2 => true,
        _ => available.left && available.top && available.top_left,
    };
    if !allowed {
        return Err(UNAVAILABLE);
    }
    match mode {
        0 => {
            target.vertical(4);
            return Ok(());
        }
        1 => {
            target.horizontal(4);
            return Ok(());
        }
        2 => {
            let value = dc(target, 0, 0, 4, available.left, available.top);
            target.fill(0, 0, 4, value);
            return Ok(());
        }
        _ => {}
    }

    // The neighbouring samples in one line, from the bottom left over the
    // corner (index 4) to the top right. Unavailable ones are never used.
    let mut e = [0i32; 13];
    if available.left {
        for y in 0..4 {
            e[3 - y] = target.left(y);
        }
    }
    if available.top_left {
        e[4] = target.top_left();
    }
    if available.top {
        for x in 0..4 {
            e[5 + x] = target.top(x);
        }
        for x in 4..8 {
            e[5 + x] = if top_right { target.top(x) } else { e[8] };
        }
    }
    let avg2 = |i: usize| (e[i] + e[i + 1] + 1) >> 1;
    // Centred on `i`; the samples past either end repeat the last one.
    let avg3 = |i: usize| (e[i.saturating_sub(1)] + 2 * e[i] + e[(i + 1).min(12)] + 2) >> 2;

    for y in 0..4 {
        for x in 0..4 {
            let value = match mode {
                // Diagonal down left
                3 => avg3(6 + x + y),
                // Diagonal down right
                4 => avg3(4 + x - y),
                // Vertical right
                5 => match (2 * x + 1).checked_sub(y) {
                    Some(z) if z % 2 == 1 => avg2(4 + x - y / 2),
                    Some(0) => avg3(4),
                    Some(_) => avg3(4 + x - y / 2),
                    None => avg3(5 - y),
                },
                // Horizontal down
                6 => match (2 * y + 1).checked_sub(x) {
                    Some(z) if z % 2 == 1 => avg2(3 + x / 2 - y),
                    Some(0) => avg3(4),
                    Some(_) => avg3(4 + x / 2 - y),
                    None => avg3(3 + x),
                },
                // Vertical left
                7 if y % 2 == 0 => avg2(5 + x + y / 2),
                7 => avg3(6 + x + y / 2),
                // Horizontal up
                _ => match x + 2 * y {
                    z @ (0 | 2 | 4) => avg2(2 - z / 2),
                    z @ (1 | 3 | 5) => avg3(2 - z / 2),
                    _ => e[0],
                },
            };
            target.row(y, x, 1)[0] = value as u8;
        }
    }
    Ok(())
}

/// The DC value for the block of `size` at (`x`, `y`) in the target, from the
/// target's left column and top row.
fn dc(target: &Target, x: usize, y: usize, size: usize, left: bool, top: bool) -> i32 {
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
        128
    } else {
        (sum + count / 2) / count
    }
}

/// Intra_16x16 prediction (clause 8.3.3).
pub(crate) fn predict_16x16(target: &mut Target, mode: u8, available: Available) -> Result<()> {
    match mode {
        0 if available.top => target.vertical(16),
        1 if available.left => target.horizontal(16),
        2 => {
            let value = dc(target, 0, 0, 16, available.left, available.top);
            target.fill(0, 0, 16, value);
        }
        3 if available.left && available.top && available.top_left => {
            target.planar(16, |sum| (5 * sum + 32) >> 6);
        }
        _ => return Err(UNAVAILABLE),
    }
    Ok(())
}

/// Chroma prediction for 4:2:0 (clause 8.3.4).
pub(crate) fn predict_chroma(target: &mut Target, mode: u8, available: Available) -> Result<()> {
    match mode {
        0 => {
            for (x, y) in [(0, 0), (4, 0), (0, 4), (4, 4)] {
                let Available { left, top, .. } = available;
                // Off the diagonal, only the nearer edge counts if it can.
                let (use_left, use_top) = match (x, y) {
                    (4, 0) if top => (false, true),
                    (0, 4) if left => (true, false),
                    _ => (left, top),
                };
                let value = dc(target, x, y, 4, use_left, use_top);
                target.fill(x, y, 4, value);
            }
        }
        1 if available.left => target.horizontal(8),
        2 if available.top => target.vertical(8),
        3 if available.left && available.top && available.top_left => {
            target.planar(8, |sum| (34 * sum + 32) >> 6);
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
        let check = |size: usize, modes: u8, predict: &dyn Fn(&mut Target, u8)| {
            for mode in 0..modes {
                let stride = 2 * size + 1;
                let mut plane = vec![77; stride * (size + 1)];
                for y in 1..=size {
                    plane[y * stride + 1..y * stride + 1 + size].fill(0);
                }
                let mut target = Target {
                    plane: &mut plane,
                    at: stride + 1,
                    stride,
                };
                predict(&mut target, mode);
                assert!(plane.iter().all(|&s| s == 77), "size {size} mode {mode}");
            }
        };
        check(4, 9, &|t, mode| predict_4x4(t, mode, ALL, true).unwrap());
        check(8, 4, &|t, mode| predict_chroma(t, mode, ALL).unwrap());
        check(16, 4, &|t, mode| predict_16x16(t, mode, ALL).unwrap());
    }

    #[test]
    fn missing_neighbours_are_errors() {
        let none = Available {
            left: false,
            top: false,
            top_left: false,
        };
        let mut plane = [0; 256];
        let mut target = Target {
            plane: &mut plane,
            at: 0,
            stride: 16,
        };
        for mode in 0..9 {
            let result = predict_4x4(&mut target, mode, none, false);
            assert_eq!(result.is_ok(), mode == 2);
        }
        for mode in 0..4 {
            assert_eq!(predict_16x16(&mut target, mode, none).is_ok(), mode == 2);
            assert_eq!(predict_chroma(&mut target, mode, none).is_ok(), mode == 0);
        }
        assert!(plane[..4].iter().all(|&s| s == 128));
    }
}
