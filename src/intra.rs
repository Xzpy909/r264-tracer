//! Intra prediction (clause 8.3).
//!
//! Each function predicts one block in place from the samples around it,
//! which have been decoded but not deblocked yet.

use std::hint::black_box;

use crate::error::{Error, Result};
use crate::sample::{Sample, grey};

const UNAVAILABLE: Error = Error::Invalid("intra prediction from unavailable samples");

/// Number of samples around an 8x8 block: 8 on the left, the corner, and 16 above. One
/// more repeats the last. 4x4 blocks use half as many.
const EDGE: usize = 26;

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

    /// The first samples of a row.
    #[inline(always)]
    fn row<const W: usize>(&mut self, y: usize) -> &mut [S; W] {
        let row = self.plane[self.at + y * self.stride..].first_chunk_mut();
        row.expect("blocks are complete")
    }

    /// Replaces the samples of a block.
    pub fn put<const N: usize>(&mut self, rows: &[[S; N]; N]) {
        for (y, row) in rows.iter().enumerate() {
            *self.row(y) = *row;
        }
    }

    /// Fills a square with sides of 4 samples.
    fn fill_4x4(&mut self, x: usize, y: usize, value: S) {
        for y in y..y + 4 {
            self.row::<8>(y)[x..x + 4].fill(value);
        }
    }

    /// Copies the row above into every row.
    fn vertical<const W: usize>(&mut self, height: usize) {
        let above: [S; W] = self.plane[self.at - self.stride..][..W]
            .try_into()
            .expect("it has this length");
        for y in 0..height {
            *self.row(y) = above;
        }
    }

    /// Extends the column on the left into every column.
    fn horizontal<const W: usize>(&mut self, height: usize) {
        for y in 0..height {
            *self.row(y) = [S::truncate(self.left(y)); W];
        }
    }

    /// Plane prediction for luma and chroma. Each side is 8 or 16 samples long.
    fn planar<const W: usize>(&mut self, height: usize) {
        let b = self.slope(W, |x| self.top(x));
        let c = self.slope(height, |y| self.left(y));
        let a = 16 * (self.left(height - 1) + self.top(W - 1));
        let [centre_x, centre_y] = [W, height].map(|size| size as i32 / 2 - 1);
        let depth = self.depth;
        // The compiler should not know these numbers: Rust 1.101 makes invalid code from them for
        // ARM and crashes. Without them, the code is also faster.
        let columns: [i32; W] = black_box(std::array::from_fn(|x| x as i32 - centre_x));
        let across = columns.map(|x| b * x);
        for y in 0..height {
            let start = a + c * (y as i32 - centre_y) + 16;
            for (sample, across) in self.row::<W>(y).iter_mut().zip(&across) {
                *sample = S::clip((start + across) >> 5, depth);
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

/// The samples around a 4x4 or 8x8 block in one line: from the bottom left over the corner,
/// at index `N`, to the top right.
pub(crate) struct Edge<S, const N: usize> {
    samples: [S; EDGE],
    available: Available,
    depth: u8,
}

impl<S: Sample, const N: usize> Edge<S, N> {
    /// Collects them. `top_right` tells whether those above and to the right can be used.
    fn new(target: &Target<S>, available: Available, top_right: bool) -> Self {
        let &Target {
            ref plane,
            at,
            stride,
            depth,
        } = target;
        let mut samples = [S::default(); EDGE];
        if available.left {
            for y in 0..N {
                samples[N - 1 - y] = plane[at + y * stride - 1];
            }
        }
        if available.top_left {
            samples[N] = plane[at - stride - 1];
        }
        if available.top {
            let above = &plane[at - stride..];
            if top_right {
                samples[N + 1..][..2 * N].copy_from_slice(&above[..2 * N]);
                samples[3 * N + 1..].fill(above[2 * N - 1]);
            } else {
                samples[N + 1..][..N].copy_from_slice(&above[..N]);
                samples[2 * N + 1..].fill(above[N - 1]);
            }
        }
        Edge {
            samples,
            available,
            depth,
        }
    }

    /// For 8x8 blocks they are smoothed first (clause 8.3.2.2.1).
    fn smooth(&mut self) {
        // A sample without a neighbour on one side counts as that neighbour itself.
        let available = self.available;
        let mut samples = self.samples;
        let corner = samples[N];
        if !available.left {
            samples[..N].fill(corner);
        }
        if !available.top {
            samples[N + 1..].fill(corner);
        }
        self.samples = averages_of_three(&samples);
        if !available.top_left {
            let [a, b] = [samples[N - 1], samples[N + 1]];
            self.samples[N - 1] = S::average_of_three(samples[N - 2], a, a);
            self.samples[N + 1] = S::average_of_three(b, b, samples[N + 2]);
        }
    }

    /// The prediction with one of the nine modes.
    pub fn predict(&self, mode: u8) -> Result<[[S; N]; N]> {
        if !is_allowed(mode, self.available) {
            return Err(UNAVAILABLE);
        }
        let mut rows = [[S::default(); N]; N];
        match mode {
            0 => rows.fill(part(&self.samples, N + 1)),
            1 => {
                for (y, row) in rows.iter_mut().enumerate() {
                    *row = [self.samples[N - 1 - y]; N];
                }
            }
            2 => rows = [[self.average(); N]; N],
            _ => directional(&self.samples, mode, &mut rows),
        }
        Ok(rows)
    }

    /// The average of the samples on the left and above.
    fn average(&self) -> S {
        let sum = |samples: &[S]| -> u32 {
            let values = samples.iter().map(|&sample| -> u32 { sample.into() });
            values.sum()
        };
        let (left, top) = (sum(&self.samples[..N]), sum(&self.samples[N + 1..][..N]));
        let n = N as u32;
        let average = match (self.available.left, self.available.top) {
            (true, true) => (left + top + n) / (2 * n),
            (true, false) => (left + n / 2) / n,
            (false, true) => (top + n / 2) / n,
            (false, false) => grey(self.depth).into(),
        };
        S::truncate(average as i32)
    }
}

/// Some samples in a row.
#[inline(always)]
fn part<S: Sample, const N: usize>(samples: &[S], at: usize) -> [S; N] {
    *samples[at..].first_chunk().expect("there are enough")
}

/// Of each sample along an edge and the next one.
fn averages_of_two<S: Sample>(samples: &[S; EDGE]) -> [S; EDGE] {
    let mut averages = *samples;
    let (a, b): ([S; 24], [S; 24]) = (part(samples, 0), part(samples, 1));
    for i in 0..24 {
        averages[i] = S::average(a[i], b[i]);
    }
    averages
}

/// Of each sample, which counts twice, and those on both sides. The samples past either end
/// repeat the last one.
fn averages_of_three<S: Sample>(samples: &[S; EDGE]) -> [S; EDGE] {
    let parts: [[S; 24]; 3] = [part(samples, 0), part(samples, 1), part(samples, 2)];
    let [a, b, c] = parts;
    let mut averages = [S::default(); EDGE];
    averages[0] = S::average_of_three(a[0], a[0], b[0]);
    for i in 0..24 {
        averages[i + 1] = S::average_of_three(a[i], b[i], c[i]);
    }
    averages[EDGE - 1] = averages[EDGE - 2];
    averages
}

/// The modes from 3 on. Each row is a part of a line of averages.
fn directional<S: Sample, const N: usize>(samples: &[S; EDGE], mode: u8, rows: &mut [[S; N]; N]) {
    let three = averages_of_three(samples);
    match mode {
        // Diagonal down left
        3 => {
            for (y, row) in rows.iter_mut().enumerate() {
                *row = part(&three, N + 2 + y);
            }
        }
        // Diagonal down right
        4 => {
            for (y, row) in rows.iter_mut().enumerate() {
                *row = part(&three, N - y);
            }
        }
        // Vertical right
        5 => {
            // One line for even and one for odd rows. They start with the left side.
            let two = averages_of_two(samples);
            let mut lines = [[S::default(); 16]; 2];
            for i in 1..N / 2 {
                lines[0][i] = three[2 * i + 1];
                lines[1][i] = three[2 * i];
            }
            lines[0][N / 2..][..N].copy_from_slice(&two[N..2 * N]);
            lines[1][N / 2..][..N].copy_from_slice(&three[N..2 * N]);
            for (y, row) in rows.iter_mut().enumerate() {
                *row = part(&lines[y % 2], N / 2 - y / 2);
            }
        }
        // Horizontal down
        6 => {
            let two = averages_of_two(samples);
            let mut line = [S::default(); 32];
            for i in 0..N {
                line[2 * i] = two[i];
                line[2 * i + 1] = three[i + 1];
            }
            line[2 * N..][..N - 2].copy_from_slice(&three[N + 1..2 * N - 1]);
            for (y, row) in rows.iter_mut().enumerate() {
                *row = part(&line, 2 * (N - 1 - y));
            }
        }
        // Vertical left
        7 => {
            let two = averages_of_two(samples);
            for (y, row) in rows.iter_mut().enumerate() {
                *row = match y % 2 {
                    0 => part(&two, N + 1 + y / 2),
                    _ => part(&three, N + 2 + y / 2),
                };
            }
        }
        // Horizontal up
        _ => {
            let two = averages_of_two(samples);
            let mut line = [samples[0]; 32];
            for i in 0..N - 1 {
                line[2 * i] = two[N - 2 - i];
                line[2 * i + 1] = three[N - 2 - i];
            }
            for (y, row) in rows.iter_mut().enumerate() {
                *row = part(&line, 2 * y);
            }
        }
    }
}

/// The samples around a 4x4 block. `top_right` tells whether the four samples above and to
/// the right can be used.
pub(crate) fn edge_4x4<S: Sample>(
    target: &Target<S>,
    available: Available,
    top_right: bool,
) -> Edge<S, 4> {
    Edge::new(target, available, top_right)
}

/// The same for the eight samples of an 8x8 block.
pub(crate) fn edge_8x8<S: Sample>(
    target: &Target<S>,
    available: Available,
    top_right: bool,
) -> Edge<S, 8> {
    let mut edge = Edge::new(target, available, top_right);
    edge.smooth();
    edge
}

/// Intra_4x4 prediction (clause 8.3.1.2). See [`edge_4x4`].
pub(crate) fn predict_4x4<S: Sample>(
    target: &mut Target<S>,
    mode: u8,
    available: Available,
    top_right: bool,
) -> Result<()> {
    let rows = edge_4x4(target, available, top_right).predict(mode)?;
    target.put(&rows);
    Ok(())
}

/// Intra_8x8 prediction (clause 8.3.2.2). See [`edge_8x8`].
pub(crate) fn predict_8x8<S: Sample>(
    target: &mut Target<S>,
    mode: u8,
    available: Available,
    top_right: bool,
) -> Result<()> {
    let rows = edge_8x8(target, available, top_right).predict(mode)?;
    target.put(&rows);
    Ok(())
}

/// The DC value for the block of `size` at (`x`, `y`) in the target, from the
/// target's left column and top row.
fn dc<S: Sample>(target: &Target<S>, x: usize, y: usize, size: usize, left: bool, top: bool) -> S {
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
    S::truncate(match count {
        0 => grey(target.depth).into(),
        _ => (sum + count / 2) / count,
    })
}

/// Intra_16x16 prediction (clause 8.3.3).
pub(crate) fn predict_16x16<S: Sample>(
    target: &mut Target<S>,
    mode: u8,
    available: Available,
) -> Result<()> {
    match mode {
        0 if available.top => target.vertical::<16>(16),
        1 if available.left => target.horizontal::<16>(16),
        2 => {
            let value = dc(target, 0, 0, 16, available.left, available.top);
            for y in 0..16 {
                *target.row(y) = [value; 16];
            }
        }
        3 if available.left && available.top && available.top_left => {
            target.planar::<16>(16);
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
                target.fill_4x4(x, y, value);
            }
        }
        1 if available.left => target.horizontal::<8>(height),
        2 if available.top => target.vertical::<8>(height),
        3 if available.left && available.top && available.top_left => {
            target.planar::<8>(height);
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

    /// A sample with a mode from 3 on, as the standard defines them. The edge is that of
    /// [`Edge`].
    fn expected(e: &[u8], n: usize, mode: u8, x: usize, y: usize) -> u8 {
        let sample = |i: usize| u16::from(e[i]);
        let avg2 = |i: usize| ((sample(i) + sample(i + 1) + 1) >> 1) as u8;
        let avg3 = |i: usize| {
            let (before, after) = (sample(i.saturating_sub(1)), sample((i + 1).min(3 * n)));
            ((before + 2 * sample(i) + after + 2) >> 2) as u8
        };
        match mode {
            3 => avg3(n + 2 + x + y),
            4 => avg3(n + x - y),
            5 => match (2 * x + 1).checked_sub(y) {
                Some(z) if z % 2 == 1 => avg2(n + x - y / 2),
                Some(_) => avg3(n + x - y / 2),
                None => avg3(n + 1 + 2 * x - y),
            },
            6 => match (2 * y + 1).checked_sub(x) {
                Some(z) if z % 2 == 1 => avg2(n - 1 + x / 2 - y),
                Some(_) => avg3(n + x / 2 - y),
                None => avg3(n - 1 + x - 2 * y),
            },
            7 if y % 2 == 0 => avg2(n + 1 + x + y / 2),
            7 => avg3(n + 2 + x + y / 2),
            _ => match x + 2 * y {
                z if z > 2 * n - 3 => e[0],
                z if z % 2 == 0 => avg2(n - 2 - z / 2),
                z => avg3(n - 2 - z / 2),
            },
        }
    }

    #[test]
    fn all_directions() {
        fn check<const N: usize>(edge: &Edge<u8, N>) {
            for mode in 3..9 {
                let rows = edge.predict(mode).unwrap();
                for (y, row) in rows.iter().enumerate() {
                    for (x, &sample) in row.iter().enumerate() {
                        let expected = expected(&edge.samples, N, mode, x, y);
                        assert_eq!(sample, expected, "{N} mode {mode}, {x}, {y}");
                    }
                }
            }
        }
        for factor in [37, 1_001, 52_391, 999_983] {
            let mut plane: Vec<u8> = (0..32 * 32).map(|i| ((i * factor) >> 5) as u8).collect();
            let target = Target {
                plane: &mut plane,
                at: 5 * 32 + 7,
                stride: 32,
                depth: 8,
            };
            for top_right in [false, true] {
                check(&edge_4x4(&target, ALL, top_right));
                check(&edge_8x8(&target, ALL, top_right));
            }
        }
    }

    /// Compares plane prediction with its formulas in clauses 8.3.3.4 and 8.3.4.4. The samples
    /// around the block rise by `right` and `down` from one to the next.
    fn check_plane<S: Sample + std::fmt::Debug>(
        (width, height): (usize, usize),
        depth: u8,
        (right, down): (i32, i32),
    ) {
        const STRIDE: usize = 19;
        let sample = |x: i32, y: i32| {
            let uneven = (7 * x + 5 * y) & 3;
            (100 + right * x + down * y + uneven).clamp(0, (1 << depth) - 1)
        };
        let mut plane: Vec<S> = (0..STRIDE * 17)
            .map(|i| S::truncate(sample((i % STRIDE) as i32 - 1, (i / STRIDE) as i32 - 1)))
            .collect();
        let slope = |size: usize, sample: &dyn Fn(i32) -> i32| {
            let half = size as i32 / 2;
            let sum: i32 = (0..half)
                .map(|i| (i + 1) * (sample(half + i) - sample(half - 2 - i)))
                .sum();
            let factor = if size == 16 { 5 } else { 34 };
            (factor * sum + 32) >> 6
        };
        let b = slope(width, &|x| sample(x, -1));
        let c = slope(height, &|y| sample(-1, y));
        let [last_x, last_y] = [width, height].map(|size| size as i32 - 1);
        let a = 16 * (sample(-1, last_y) + sample(last_x, -1));

        let mut target = Target {
            plane: &mut plane,
            at: STRIDE + 1,
            stride: STRIDE,
            depth,
        };
        match width {
            16 => predict_16x16(&mut target, 3, ALL).unwrap(),
            _ => predict_chroma(&mut target, height, 3, ALL, [true; 2]).unwrap(),
        }
        for (y, x) in (0..height).flat_map(|y| (0..width).map(move |x| (y, x))) {
            let (from_x, from_y) = (x as i32 - last_x / 2, y as i32 - last_y / 2);
            let expected = (a + b * from_x + c * from_y + 16) >> 5;
            assert_eq!(
                plane[(y + 1) * STRIDE + x + 1],
                S::clip(expected, depth),
                "{width}x{height}, {depth} bits, {right} right, {down} down, at {x}, {y}"
            );
        }
    }

    #[test]
    fn planes() {
        for size in [(16, 16), (8, 8), (8, 16)] {
            for slopes in [(0, 0), (3, 1), (-2, 5), (13, -9), (-31, -40), (90, 70)] {
                check_plane::<u8>(size, 8, slopes);
                check_plane::<u16>(size, 10, slopes);
                check_plane::<u16>(size, 14, (60 * slopes.0, 60 * slopes.1));
            }
        }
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
