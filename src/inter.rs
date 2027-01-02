//! Inter prediction: fractional sample interpolation (clause 8.4.2.2) and
//! weighting (8.4.2.3).

use crate::frame::ChromaFormat;
use crate::sample::{Format, Planes, Sample, with_planes};
use crate::shared::View;

/// A motion vector in quarter luma samples.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct MotionVector {
    pub x: i16,
    pub y: i16,
}

/// A rectangle of luma samples in the picture.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Area {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

/// A reference picture with a motion vector and what to add to the vertical
/// part of it for 4:2:0 chroma. Its lines in the two fields of a frame are not
/// where those of luma are, so vectors between them need that.
pub(crate) type Prediction<'a> = (&'a View, MotionVector, i16);

/// Samples that the interpolation filter needs before and after a block.
const BEFORE: usize = 2;
const MARGIN: usize = BEFORE + 3;
const BUFFER_STRIDE: usize = 16 + MARGIN;

/// Weights for the predictions from list 0 and 1.
#[derive(Debug, Clone, Default)]
pub(crate) struct Weights {
    /// `logWD` for luma and chroma.
    pub log2_denominators: [u8; 2],
    /// For each list: (weight, offset) for Y, Cb and Cr.
    pub factors: [[(i16, i8); 3]; 2],
}

impl Weights {
    fn of_plane(&self, plane: usize, depth: u8) -> PlaneWeights {
        PlaneWeights {
            log2_denominator: self.log2_denominators[usize::from(plane > 0)],
            factors: [0, 1].map(|list| {
                let (weight, offset) = self.factors[list][plane];
                // Offsets are in units of 8-bit samples.
                (weight.into(), i32::from(offset) << (depth - 8))
            }),
        }
    }
}

/// Where the lines of the current picture are in its luma plane. In the chroma
/// planes, whose rows are half as long, both numbers are half as large.
#[derive(Clone, Copy)]
pub(crate) struct Lines {
    /// Index of the first sample, at the start of line 0 or 1. Of a frame, only
    /// one field may be meant.
    pub start: usize,
    pub stride: usize,
}

/// Predicts an area of all three planes from one or two reference pictures.
/// Without `weights` two predictions are averaged.
pub(crate) fn predict(
    planes: &mut Planes,
    format: Format,
    lines: Lines,
    area: Area,
    sources: [Option<Prediction>; 2],
    weights: Option<&Weights>,
) {
    with_planes!(planes, planes => {
        predict_planes(planes, format, lines, area, sources, weights);
    });
}

/// The same for planes of a certain type.
pub(crate) fn predict_planes<S: Sample>(
    planes: &mut [Vec<S>; 3],
    format: Format,
    lines: Lines,
    area: Area,
    sources: [Option<Prediction>; 2],
    weights: Option<&Weights>,
) {
    for (plane, samples) in planes.iter_mut().enumerate() {
        let (shift_x, shift_y) = format.shifts(plane);
        let area = Area {
            x: area.x >> shift_x,
            y: area.y >> shift_y,
            width: area.width >> shift_x,
            height: area.height >> shift_y,
        };
        let stride = lines.stride >> shift_x;
        let depth = format.depth(plane);
        let weights = weights.map(|weights| weights.of_plane(plane, depth));
        let plane_of = |picture| PlaneOf {
            picture,
            plane,
            depth,
        };
        let sources = sources.map(|s| {
            s.map(|(picture, vector, chroma_offset)| {
                let (x, y) = (i32::from(vector.x), i32::from(vector.y));
                // In quarters of a luma sample and in eighths of a chroma sample,
                // unless there are as many of them.
                let y = match (plane, format.chroma) {
                    (0, _) => y,
                    (_, ChromaFormat::Yuv420) => y + i32::from(chroma_offset),
                    (_, ChromaFormat::Yuv422) => 2 * y,
                    (_, ChromaFormat::Yuv444) => y,
                };
                (plane_of(picture), (x, y))
            })
        });
        let target = &mut samples[(lines.start >> shift_x) + area.y * stride + area.x..];
        match (area.width, format.is_like_luma(plane)) {
            (16, true) => {
                predict_plane::<S, 16>(target, stride, area, sources, weights, luma::<S, 16>)
            }
            (8, true) => {
                predict_plane::<S, 8>(target, stride, area, sources, weights, luma::<S, 8>)
            }
            (_, true) => {
                predict_plane::<S, 4>(target, stride, area, sources, weights, luma::<S, 4>)
            }
            (8, _) => predict_plane::<S, 8>(target, stride, area, sources, weights, chroma::<S, 8>),
            (4, _) => predict_plane::<S, 4>(target, stride, area, sources, weights, chroma::<S, 4>),
            _ => predict_plane::<S, 2>(target, stride, area, sources, weights, chroma::<S, 2>),
        }
    }
}

/// Weights a block of 8-bit samples in rows of 16 that is predicted from `list` alone, for
/// the encoder. `size` is that in the plane.
#[cfg(feature = "unstable-encoder")]
pub(crate) fn weight_block(
    samples: &mut [u8; 256],
    (width, height): (usize, usize),
    weights: &Weights,
    plane: usize,
    list: usize,
) {
    let weights = weights.of_plane(plane, 8);
    let rows = samples.chunks_mut(16).take(height);
    match width {
        16 => weight_rows::<u8, 16>(rows, &weights, list, 8),
        8 => weight_rows::<u8, 8>(rows, &weights, list, 8),
        4 => weight_rows::<u8, 4>(rows, &weights, list, 8),
        _ => weight_rows::<u8, 2>(rows, &weights, list, 8),
    }
}

/// Combines such blocks from list 0 and from list 1, which are given with the distance
/// between their rows.
#[cfg(feature = "unstable-encoder")]
pub(crate) fn combine_blocks(
    sources: [(&[u8], usize); 2],
    (width, height): (usize, usize),
    weights: Option<&Weights>,
    plane: usize,
    out: &mut [u8; 256],
) {
    let weights = weights.map(|weights| weights.of_plane(plane, 8));
    let combine = match width {
        16 => combine_blocks_of_width::<16>,
        8 => combine_blocks_of_width::<8>,
        4 => combine_blocks_of_width::<4>,
        _ => combine_blocks_of_width::<2>,
    };
    combine(sources, height, weights, out);
}

#[cfg(feature = "unstable-encoder")]
fn combine_blocks_of_width<const W: usize>(
    sources: [(&[u8], usize); 2],
    height: usize,
    weights: Option<PlaneWeights>,
    out: &mut [u8; 256],
) {
    for (y, out) in out.chunks_exact_mut(16).take(height).enumerate() {
        let [a, b] = sources.map(|(samples, stride)| row_of::<u8, W>(&samples[y * stride..]));
        *row_mut::<u8, W>(out) = match &weights {
            None => average(a, b),
            Some(weights) => weight_two(a, b, weights, 8),
        };
    }
}

/// A plane of a reference picture.
#[derive(Clone, Copy)]
struct PlaneOf<'a> {
    picture: &'a View,
    plane: usize,
    depth: u8,
}

/// The weights for one plane.
struct PlaneWeights {
    log2_denominator: u8,
    factors: [(i32, i32); 2],
}

/// Predicts a block of `W` columns in one plane. `target` starts at its first
/// sample. Fixed widths let the compiler use vector instructions.
fn predict_plane<S: Sample, const W: usize>(
    target: &mut [S],
    stride: usize,
    area: Area,
    sources: [Option<(PlaneOf, (i32, i32))>; 2],
    weights: Option<PlaneWeights>,
    interpolate: fn(PlaneOf, Area, (i32, i32), &mut [S], usize),
) {
    let (list, first, second) = match sources {
        [Some(first), second] => (0, first, second),
        [None, Some(second)] => (1, second, None),
        [None, None] => return,
    };
    let depth = first.0.depth;
    interpolate(first.0, area, first.1, target, stride);
    let rows = target.chunks_mut(stride).take(area.height);
    let Some(second) = second else {
        if let Some(weights) = weights {
            weight_rows::<S, W>(rows, &weights, list, depth);
        }
        return;
    };
    let mut other = [S::default(); 256];
    interpolate(second.0, area, second.1, &mut other, 16);
    combine::<S, W>(rows, &other, weights.as_ref(), depth);
}

/// Weights the prediction from one list.
fn weight_rows<'a, S: Sample, const W: usize>(
    rows: impl Iterator<Item = &'a mut [S]>,
    weights: &PlaneWeights,
    list: usize,
    depth: u8,
) {
    let (weight, offset) = weights.factors[list];
    for row in rows {
        weight_one::<S, W>(row, weights.log2_denominator, weight, offset, depth);
    }
}

/// Averages the prediction from list 0 with that from list 1, which is in rows of 16.
fn combine<'a, S: Sample, const W: usize>(
    rows: impl Iterator<Item = &'a mut [S]>,
    other: &[S; 256],
    weights: Option<&PlaneWeights>,
    depth: u8,
) {
    for (row, other) in rows.zip(other.chunks_exact(16)) {
        let (row, other) = (row_mut::<S, W>(row), row_of::<S, W>(other));
        *row = match weights {
            None => average(row, other),
            Some(weights) => weight_two(row, other, weights, depth),
        };
    }
}

fn row_of<S, const W: usize>(samples: &[S]) -> &[S; W] {
    samples.first_chunk().expect("a whole row")
}

fn row_mut<S, const W: usize>(samples: &mut [S]) -> &mut [S; W] {
    samples.first_chunk_mut().expect("a whole row")
}

fn average<S: Sample, const W: usize>(a: &[S; W], b: &[S; W]) -> [S; W] {
    let mut out = [S::default(); W];
    for i in 0..W {
        out[i] = S::average(a[i], b[i]);
    }
    out
}

fn weight_one<S: Sample, const W: usize>(
    row: &mut [S],
    log2_denominator: u8,
    weight: i32,
    offset: i32,
    depth: u8,
) {
    let rounding = (1 << log2_denominator) >> 1;
    for sample in row_mut::<S, W>(row) {
        let value: i32 = (*sample).into();
        let weighted = (value * weight + rounding) >> log2_denominator;
        *sample = S::clip(weighted + offset, depth);
    }
}

fn weight_two<S: Sample, const W: usize>(
    a: &[S; W],
    b: &[S; W],
    weights: &PlaneWeights,
    depth: u8,
) -> [S; W] {
    let [(weight_0, offset_0), (weight_1, offset_1)] = weights.factors;
    let offset = (offset_0 + offset_1 + 1) >> 1;
    let shift = weights.log2_denominator + 1;
    let rounding = 1 << weights.log2_denominator;
    let mut out = [S::default(); W];
    for i in 0..W {
        let (a, b): (i32, i32) = (a[i].into(), b[i].into());
        let sum = a * weight_0 + b * weight_1;
        out[i] = S::clip(((sum + rounding) >> shift) + offset, depth);
    }
    out
}

/// The samples that a block is interpolated from.
struct Source<'a, S> {
    samples: &'a [S],
    stride: usize,
}

impl<'a, S: Sample> Source<'a, S> {
    /// Finds a block in a plane. If parts of it are outside the plane, it is
    /// put together in `buffer`, with the edge samples of the plane repeated.
    fn new(
        PlaneOf { picture, plane, .. }: PlaneOf<'a>,
        (x, y): (i32, i32),
        (width, height): (usize, usize),
        buffer: &'a mut [S; BUFFER_STRIDE * BUFFER_STRIDE],
    ) -> Source<'a, S> {
        let (columns, lines) = (picture.width(plane), picture.lines(plane));
        if x >= 0 && y >= 0 && x as usize + width <= columns && y as usize + height <= lines {
            return Source {
                samples: &picture.samples(plane, y as usize)[x as usize..],
                stride: picture.stride(plane),
            };
        }
        for (row, out) in buffer
            .chunks_exact_mut(BUFFER_STRIDE)
            .take(height)
            .enumerate()
        {
            let y = (y + row as i32).clamp(0, lines as i32 - 1);
            let line = &picture.samples::<S>(plane, y as usize)[..columns];
            for (i, sample) in out[..width].iter_mut().enumerate() {
                *sample = line[(x + i as i32).clamp(0, columns as i32 - 1) as usize];
            }
        }
        Source {
            samples: buffer,
            stride: BUFFER_STRIDE,
        }
    }

    #[inline(always)]
    fn row<const W: usize>(&self, x: usize, y: usize) -> &[S; W] {
        row_of(&self.samples[y * self.stride + x..])
    }
}

/// Puts the rows of a block of `W` columns into `out`.
#[inline(always)]
fn fill<S: Sample, const W: usize>(
    out: &mut [S],
    stride: usize,
    height: usize,
    row: impl Fn(usize) -> [S; W],
) {
    for (y, out) in out.chunks_mut(stride).take(height).enumerate() {
        *row_mut(out) = row(y);
    }
}

/// The 6-tap filter for half positions, between the third and the fourth of
/// the given rows. For horizontal filtering these are one row six times, each
/// a sample further to the right.
#[inline(always)]
fn six_tap<S: Sample, const W: usize>(s: [&[S; W]; 6]) -> [S::Sum; W] {
    let mut out = [S::Sum::default(); W];
    for i in 0..W {
        out[i] = S::six_tap([s[0][i], s[1][i], s[2][i], s[3][i], s[4][i], s[5][i]]);
    }
    out
}

/// Rounds what [`six_tap`] returns.
#[inline(always)]
fn round<S: Sample, const W: usize>(sums: [S::Sum; W], depth: u8) -> [S; W] {
    let mut out = [S::default(); W];
    for i in 0..W {
        out[i] = S::round(sums[i], depth);
    }
    out
}

/// Luma interpolation.
fn luma<S: Sample, const W: usize>(
    plane: PlaneOf,
    area: Area,
    (mv_x, mv_y): (i32, i32),
    out: &mut [S],
    out_stride: usize,
) {
    let mut buffer = [S::default(); BUFFER_STRIDE * BUFFER_STRIDE];
    let depth = plane.depth;
    let source = Source::<S>::new(
        plane,
        (
            area.x as i32 + (mv_x >> 2) - BEFORE as i32,
            area.y as i32 + (mv_y >> 2) - BEFORE as i32,
        ),
        (W + MARGIN, area.height + MARGIN),
        &mut buffer,
    );
    let height = area.height;

    // Rows of whole positions, and of half positions to the right of and below
    // them. A 1 as `x` or `y` stands for the next position.
    let whole = |x: usize, y: usize| *source.row(BEFORE + x, BEFORE + y);
    let sums_x = |y: usize| {
        six_tap([
            source.row(0, y),
            source.row(1, y),
            source.row(2, y),
            source.row(3, y),
            source.row(4, y),
            source.row(5, y),
        ])
    };
    let half_x = |y: usize| round(sums_x(BEFORE + y), depth);
    let half_y = |x: usize, y: usize| {
        let row = |i: usize| source.row(BEFORE + x, y + i);
        round(
            six_tap([row(0), row(1), row(2), row(3), row(4), row(5)]),
            depth,
        )
    };

    // Quarter positions average the two nearest whole or half positions.
    let fraction = ((mv_x & 3) as usize, (mv_y & 3) as usize);
    match fraction {
        (0, 0) => fill(out, out_stride, height, |y| whole(0, y)),
        (2, 0) => fill(out, out_stride, height, half_x),
        (0, 2) => fill(out, out_stride, height, |y| half_y(0, y)),
        (fx, 0) => fill(out, out_stride, height, |y| {
            average(&half_x(y), &whole(fx / 2, y))
        }),
        (0, fy) => fill(out, out_stride, height, |y| {
            average(&half_y(0, y), &whole(0, y + fy / 2))
        }),
        (fx @ (1 | 3), fy @ (1 | 3)) => fill(out, out_stride, height, |y| {
            average(&half_x(y + fy / 2), &half_y(fx / 2, y))
        }),
        (fx, fy) => {
            // The centre, filtered in both directions without rounding between.
            let mut sums = [[S::Sum::default(); W]; BUFFER_STRIDE];
            for (y, sums) in sums.iter_mut().take(height + MARGIN).enumerate() {
                *sums = sums_x(y);
            }
            let centre = |y: usize| centre(sums[y..].first_chunk().expect("six rows"), depth);
            match (fx, fy) {
                (2, 2) => fill(out, out_stride, height, centre),
                (2, fy) => fill(out, out_stride, height, |y| {
                    average(&centre(y), &round(sums[BEFORE + y + fy / 2], depth))
                }),
                (fx, _) => fill(out, out_stride, height, |y| {
                    average(&centre(y), &half_y(fx / 2, y))
                }),
            }
        }
    }
}

/// The 6-tap filter over sums from the same filter in the other direction.
#[inline(always)]
fn centre<S: Sample, const W: usize>(s: &[[S::Sum; W]; 6], depth: u8) -> [S; W] {
    let mut out = [S::default(); W];
    for i in 0..W {
        let s = |row: usize| -> i32 { s[row][i].into() };
        let sum = s(0) + s(5) - 5 * (s(1) + s(4)) + 20 * (s(2) + s(3));
        out[i] = S::clip((sum + 512) >> 10, depth);
    }
    out
}

/// Bilinear chroma interpolation in eighths of a sample.
fn chroma<S: Sample, const W: usize>(
    plane: PlaneOf,
    area: Area,
    (mv_x, mv_y): (i32, i32),
    out: &mut [S],
    out_stride: usize,
) {
    let mut buffer = [S::default(); BUFFER_STRIDE * BUFFER_STRIDE];
    let source = Source::<S>::new(
        plane,
        (area.x as i32 + (mv_x >> 3), area.y as i32 + (mv_y >> 3)),
        (W + 1, area.height + 1),
        &mut buffer,
    );
    let (fx, fy) = ((mv_x & 7) as u16, (mv_y & 7) as u16);
    if (fx, fy) == (0, 0) {
        fill(out, out_stride, area.height, |y| *source.row::<W>(0, y));
        return;
    }
    let weights = [(8 - fx) * (8 - fy), fx * (8 - fy), (8 - fx) * fy, fx * fy];
    // 16 bits have just enough room for samples of 10 bits.
    let is_deep = S::depth(plane.depth) > 10;
    fill(out, out_stride, area.height, |y| {
        let (a, b) = (source.row::<W>(0, y), source.row::<W>(1, y));
        let (c, d) = (source.row::<W>(0, y + 1), source.row::<W>(1, y + 1));
        let mut row = [S::default(); W];
        if is_deep {
            let weights = weights.map(u32::from);
            for i in 0..W {
                let [a, b, c, d]: [u32; 4] = [a[i], b[i], c[i], d[i]].map(Into::into);
                let sum = a * weights[0] + b * weights[1] + c * weights[2] + d * weights[3];
                row[i] = S::truncate(((sum + 32) >> 6) as i32);
            }
        } else {
            for i in 0..W {
                let [a, b, c, d]: [u16; 4] = [a[i], b[i], c[i], d[i]].map(Into::into);
                let sum = a * weights[0] + b * weights[1] + c * weights[2] + d * weights[3];
                row[i] = S::truncate(((sum + 32) >> 6).into());
            }
        }
        row
    });
}
