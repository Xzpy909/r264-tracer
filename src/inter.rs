//! Inter prediction: fractional sample interpolation (clause 8.4.2.2) and
//! weighting (8.4.2.3).

use crate::shared::{Planes, SharedPicture};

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

/// Predicts an area of all three planes from one or two reference pictures.
/// `luma_stride` is that of the luma planes; the chroma stride is half of it.
/// Without `weights` two predictions are averaged.
pub(crate) fn predict(
    planes: &mut Planes,
    luma_stride: usize,
    area: Area,
    sources: [Option<(&SharedPicture, MotionVector)>; 2],
    weights: Option<&Weights>,
) {
    for (plane, samples) in planes.iter_mut().enumerate() {
        let shift = usize::from(plane > 0);
        let area = Area {
            x: area.x >> shift,
            y: area.y >> shift,
            width: area.width >> shift,
            height: area.height >> shift,
        };
        let stride = luma_stride >> shift;
        let weights = weights.map(|w| PlaneWeights {
            log2_denominator: w.log2_denominators[shift],
            factors: [0, 1].map(|list| w.factors[list][plane]),
        });
        let sources =
            sources.map(|s| s.map(|(picture, vector)| (PlaneOf { picture, plane }, vector)));
        let target = &mut samples[area.y * stride + area.x..];
        match (area.width, plane) {
            (16, 0) => predict_plane::<16>(target, stride, area, sources, weights, luma::<16>),
            (8, 0) => predict_plane::<8>(target, stride, area, sources, weights, luma::<8>),
            (_, 0) => predict_plane::<4>(target, stride, area, sources, weights, luma::<4>),
            (8, _) => predict_plane::<8>(target, stride, area, sources, weights, chroma::<8>),
            (4, _) => predict_plane::<4>(target, stride, area, sources, weights, chroma::<4>),
            _ => predict_plane::<2>(target, stride, area, sources, weights, chroma::<2>),
        }
    }
}

/// A plane of a reference picture.
#[derive(Clone, Copy)]
struct PlaneOf<'a> {
    picture: &'a SharedPicture,
    plane: usize,
}

/// The weights for one plane.
struct PlaneWeights {
    log2_denominator: u8,
    factors: [(i16, i8); 2],
}

/// Predicts a block of `W` columns in one plane. `target` starts at its first
/// sample. Fixed widths let the compiler use vector instructions.
fn predict_plane<const W: usize>(
    target: &mut [u8],
    stride: usize,
    area: Area,
    sources: [Option<(PlaneOf, MotionVector)>; 2],
    weights: Option<PlaneWeights>,
    interpolate: fn(PlaneOf, Area, MotionVector, &mut [u8], usize),
) {
    let (list, first, second) = match sources {
        [Some(first), second] => (0, first, second),
        [None, Some(second)] => (1, second, None),
        [None, None] => return,
    };
    interpolate(first.0, area, first.1, target, stride);
    let rows = target.chunks_mut(stride).take(area.height);
    let Some(second) = second else {
        if let Some(weights) = weights {
            let (weight, offset) = weights.factors[list];
            for row in rows {
                weight_one::<W>(row, weights.log2_denominator, weight, offset);
            }
        }
        return;
    };
    let mut other = [0; 256];
    interpolate(second.0, area, second.1, &mut other, 16);
    for (row, other) in rows.zip(other.chunks_exact(16)) {
        let (row, other) = (row_mut::<W>(row), row_of::<W>(other));
        *row = match &weights {
            None => average(row, other),
            Some(weights) => weight_two(row, other, weights),
        };
    }
}

fn row_of<const W: usize>(samples: &[u8]) -> &[u8; W] {
    samples.first_chunk().expect("a whole row")
}

fn row_mut<const W: usize>(samples: &mut [u8]) -> &mut [u8; W] {
    samples.first_chunk_mut().expect("a whole row")
}

fn average<const W: usize>(a: &[u8; W], b: &[u8; W]) -> [u8; W] {
    let mut out = [0; W];
    for i in 0..W {
        out[i] = ((u16::from(a[i]) + u16::from(b[i]) + 1) >> 1) as u8;
    }
    out
}

fn weight_one<const W: usize>(row: &mut [u8], log2_denominator: u8, weight: i16, offset: i8) {
    let rounding = (1 << log2_denominator) >> 1;
    for sample in row_mut::<W>(row) {
        let weighted = (i32::from(*sample) * i32::from(weight) + rounding) >> log2_denominator;
        *sample = clip(weighted + i32::from(offset));
    }
}

fn weight_two<const W: usize>(a: &[u8; W], b: &[u8; W], weights: &PlaneWeights) -> [u8; W] {
    let [(weight_0, offset_0), (weight_1, offset_1)] = weights
        .factors
        .map(|(weight, offset)| (i32::from(weight), i32::from(offset)));
    let offset = (offset_0 + offset_1 + 1) >> 1;
    let shift = weights.log2_denominator + 1;
    let rounding = 1 << weights.log2_denominator;
    let mut out = [0; W];
    for i in 0..W {
        let sum = i32::from(a[i]) * weight_0 + i32::from(b[i]) * weight_1;
        out[i] = clip(((sum + rounding) >> shift) + offset);
    }
    out
}

fn clip(value: i32) -> u8 {
    value.clamp(0, 255) as u8
}

/// The samples that a block is interpolated from.
struct Source<'a> {
    samples: &'a [u8],
    stride: usize,
}

impl<'a> Source<'a> {
    /// Finds a block in a plane. If parts of it are outside the plane, it is
    /// put together in `buffer`, with the edge samples of the plane repeated.
    fn new(
        PlaneOf { picture, plane }: PlaneOf<'a>,
        (x, y): (i32, i32),
        (width, height): (usize, usize),
        buffer: &'a mut [u8; BUFFER_STRIDE * BUFFER_STRIDE],
    ) -> Source<'a> {
        let (stride, lines) = (picture.stride(plane), picture.lines(plane));
        if x >= 0 && y >= 0 && x as usize + width <= stride && y as usize + height <= lines {
            return Source {
                samples: &picture.samples(plane, y as usize)[x as usize..],
                stride,
            };
        }
        for (row, out) in buffer
            .chunks_exact_mut(BUFFER_STRIDE)
            .take(height)
            .enumerate()
        {
            let y = (y + row as i32).clamp(0, lines as i32 - 1);
            let line = &picture.samples(plane, y as usize)[..stride];
            for (i, sample) in out[..width].iter_mut().enumerate() {
                *sample = line[(x + i as i32).clamp(0, stride as i32 - 1) as usize];
            }
        }
        Source {
            samples: buffer,
            stride: BUFFER_STRIDE,
        }
    }

    #[inline(always)]
    fn row<const W: usize>(&self, x: usize, y: usize) -> &[u8; W] {
        row_of(&self.samples[y * self.stride + x..])
    }
}

/// Puts the rows of a block of `W` columns into `out`.
#[inline(always)]
fn fill<const W: usize>(
    out: &mut [u8],
    stride: usize,
    height: usize,
    row: impl Fn(usize) -> [u8; W],
) {
    for (y, out) in out.chunks_mut(stride).take(height).enumerate() {
        *row_mut(out) = row(y);
    }
}

/// The 6-tap filter for half positions, between the third and the fourth of
/// the given rows. For horizontal filtering these are one row six times, each
/// a sample further to the right.
#[inline(always)]
fn six_tap<const W: usize>(s: [&[u8; W]; 6]) -> [i16; W] {
    let mut out = [0; W];
    for i in 0..W {
        let s = |row: usize| i16::from(s[row][i]);
        out[i] = s(0) + s(5) - 5 * (s(1) + s(4)) + 20 * (s(2) + s(3));
    }
    out
}

/// Rounds what [`six_tap`] returns.
#[inline(always)]
fn round<const W: usize>(sums: [i16; W]) -> [u8; W] {
    let mut out = [0; W];
    for i in 0..W {
        out[i] = ((sums[i] + 16) >> 5).clamp(0, 255) as u8;
    }
    out
}

/// Luma interpolation.
fn luma<const W: usize>(
    plane: PlaneOf,
    area: Area,
    vector: MotionVector,
    out: &mut [u8],
    out_stride: usize,
) {
    let (mv_x, mv_y) = (i32::from(vector.x), i32::from(vector.y));
    let mut buffer = [0; BUFFER_STRIDE * BUFFER_STRIDE];
    let source = Source::new(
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
    let whole = |x: usize, y: usize| *source.row::<W>(BEFORE + x, BEFORE + y);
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
    let half_x = |y: usize| round(sums_x(BEFORE + y));
    let half_y = |x: usize, y: usize| {
        let row = |i: usize| source.row(BEFORE + x, y + i);
        round(six_tap([row(0), row(1), row(2), row(3), row(4), row(5)]))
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
            let mut sums = [[0; W]; BUFFER_STRIDE];
            for (y, sums) in sums.iter_mut().take(height + MARGIN).enumerate() {
                *sums = sums_x(y);
            }
            let centre = |y: usize| centre(sums[y..].first_chunk().expect("six rows"));
            match (fx, fy) {
                (2, 2) => fill(out, out_stride, height, centre),
                (2, fy) => fill(out, out_stride, height, |y| {
                    average(&centre(y), &round(sums[BEFORE + y + fy / 2]))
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
fn centre<const W: usize>(s: &[[i16; W]; 6]) -> [u8; W] {
    let mut out = [0; W];
    for i in 0..W {
        let s = |row: usize| i32::from(s[row][i]);
        out[i] = clip((s(0) + s(5) - 5 * (s(1) + s(4)) + 20 * (s(2) + s(3)) + 512) >> 10);
    }
    out
}

/// Bilinear chroma interpolation in eighths of a sample.
fn chroma<const W: usize>(
    plane: PlaneOf,
    area: Area,
    vector: MotionVector,
    out: &mut [u8],
    out_stride: usize,
) {
    let (mv_x, mv_y) = (i32::from(vector.x), i32::from(vector.y));
    let mut buffer = [0; BUFFER_STRIDE * BUFFER_STRIDE];
    let source = Source::new(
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
    fill(out, out_stride, area.height, |y| {
        let (a, b) = (source.row::<W>(0, y), source.row::<W>(1, y));
        let (c, d) = (source.row::<W>(0, y + 1), source.row::<W>(1, y + 1));
        let mut row = [0; W];
        for i in 0..W {
            let sum = u16::from(a[i]) * weights[0]
                + u16::from(b[i]) * weights[1]
                + u16::from(c[i]) * weights[2]
                + u16::from(d[i]) * weights[3];
            row[i] = ((sum + 32) >> 6) as u8;
        }
        row
    });
}
