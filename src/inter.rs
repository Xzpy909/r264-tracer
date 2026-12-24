//! Inter prediction: fractional sample interpolation (clause 8.4.2.2) and
//! weighting (8.4.2.3).

use crate::frame::Planes;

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

/// Samples that the interpolation filter needs on each side: 2 before and 3
/// after the block.
const MARGIN: usize = 5;
const SOURCE_STRIDE: usize = 16 + MARGIN;

type Source = [u8; SOURCE_STRIDE * SOURCE_STRIDE];
type Block = [u8; 256];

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
    sources: [Option<(&Planes, MotionVector)>; 2],
    weights: Option<&Weights>,
) {
    let mut predictions = [[[0; 256]; 3]; 2];
    for (blocks, source) in predictions.iter_mut().zip(sources) {
        if let Some((reference, vector)) = source {
            predict_from(reference, luma_stride, area, vector, blocks);
        }
    }
    let [first, second] = &mut predictions;
    for (plane, samples) in planes.iter_mut().enumerate() {
        let shift = usize::from(plane > 0);
        let (first, second) = (&mut first[plane], &mut second[plane]);
        let weights = weights.map(|w| {
            let factors = [0, 1].map(|list| w.factors[list][plane]);
            (w.log2_denominators[shift], factors)
        });
        let block = match (sources, weights) {
            ([Some(_), Some(_)], None) => {
                for (a, b) in first.iter_mut().zip(second) {
                    *a = a.midpoint(*b) + ((*a ^ *b) & 1);
                }
                first
            }
            ([Some(_), Some(_)], Some((log2_denominator, factors))) => {
                weight_two(first, second, log2_denominator, factors);
                first
            }
            ([only_first, _], weights) => {
                let (list, block) = match only_first {
                    Some(_) => (0, first),
                    None => (1, second),
                };
                if let Some((log2_denominator, factors)) = weights {
                    weight_one(block, log2_denominator, factors[list]);
                }
                block
            }
        };
        let area = Area {
            x: area.x >> shift,
            y: area.y >> shift,
            width: area.width >> shift,
            height: area.height >> shift,
        };
        store(samples, luma_stride >> shift, area, block);
    }
}

fn weight_one(block: &mut Block, log2_denominator: u8, (weight, offset): (i16, i8)) {
    let rounding = (1 << log2_denominator) >> 1;
    for sample in block {
        let weighted = (i32::from(*sample) * i32::from(weight) + rounding) >> log2_denominator;
        *sample = clip(weighted + i32::from(offset));
    }
}

fn weight_two(first: &mut Block, second: &Block, log2_denominator: u8, factors: [(i16, i8); 2]) {
    let [(weight_0, offset_0), (weight_1, offset_1)] =
        factors.map(|(weight, offset)| (i32::from(weight), i32::from(offset)));
    let offset = (offset_0 + offset_1 + 1) >> 1;
    for (a, b) in first.iter_mut().zip(second) {
        let sum = i32::from(*a) * weight_0 + i32::from(*b) * weight_1;
        let rounded = (sum + (1 << log2_denominator)) >> (log2_denominator + 1);
        *a = clip(rounded + offset);
    }
}

/// Predicts the blocks of all three planes from one picture.
fn predict_from(
    reference: &Planes,
    luma_stride: usize,
    area: Area,
    vector: MotionVector,
    blocks: &mut [Block; 3],
) {
    let (mv_x, mv_y) = (i32::from(vector.x), i32::from(vector.y));
    let mut source = [0; SOURCE_STRIDE * SOURCE_STRIDE];
    fetch(
        &reference[0],
        luma_stride,
        area.x as i32 + (mv_x >> 2) - 2,
        area.y as i32 + (mv_y >> 2) - 2,
        area.width + MARGIN,
        area.height + MARGIN,
        &mut source,
    );
    interpolate_luma(
        &source,
        area.width,
        area.height,
        (mv_x & 3, mv_y & 3),
        &mut blocks[0],
    );

    let stride = luma_stride / 2;
    let area = Area {
        x: area.x / 2,
        y: area.y / 2,
        width: area.width / 2,
        height: area.height / 2,
    };
    for plane in 1..3 {
        fetch(
            &reference[plane],
            stride,
            area.x as i32 + (mv_x >> 3),
            area.y as i32 + (mv_y >> 3),
            area.width + 1,
            area.height + 1,
            &mut source,
        );
        interpolate_chroma(&source, area, (mv_x & 7, mv_y & 7), &mut blocks[plane]);
    }
}

fn store(plane: &mut [u8], stride: usize, area: Area, block: &Block) {
    for (y, row) in block.chunks_exact(16).take(area.height).enumerate() {
        let start = (area.y + y) * stride + area.x;
        plane[start..start + area.width].copy_from_slice(&row[..area.width]);
    }
}

/// Copies a block out of a plane. Outside the plane its edge samples repeat.
fn fetch(
    plane: &[u8],
    stride: usize,
    x: i32,
    y: i32,
    width: usize,
    height: usize,
    out: &mut Source,
) {
    let last_row = (plane.len() / stride) as i32 - 1;
    let inside = x >= 0 && x as usize + width <= stride;
    for (row, out) in out.chunks_exact_mut(SOURCE_STRIDE).take(height).enumerate() {
        let start = (y + row as i32).clamp(0, last_row) as usize * stride;
        let line = &plane[start..start + stride];
        if inside {
            out[..width].copy_from_slice(&line[x as usize..x as usize + width]);
        } else {
            for (i, sample) in out[..width].iter_mut().enumerate() {
                *sample = line[(x + i as i32).clamp(0, stride as i32 - 1) as usize];
            }
        }
    }
}

/// The 6-tap filter over samples `step` apart, for the half position between
/// `at` and the sample after it.
#[inline]
fn six_tap<T: Copy + Into<i32>>(samples: &[T], at: usize, step: usize) -> i32 {
    let s = |i: usize| -> i32 { samples[at + i * step - 2 * step].into() };
    s(0) + s(5) - 5 * (s(1) + s(4)) + 20 * (s(2) + s(3))
}

fn clip(value: i32) -> u8 {
    value.clamp(0, 255) as u8
}

/// Luma interpolation. The block starts 2 rows and 2 columns into `source`.
fn interpolate_luma(
    source: &Source,
    width: usize,
    height: usize,
    fraction: (i32, i32),
    out: &mut Block,
) {
    let index = |x: usize, y: usize| (y + 2) * SOURCE_STRIDE + x + 2;
    let fill = |sample: &dyn Fn(usize, usize) -> u8, out: &mut Block| {
        for y in 0..height {
            for x in 0..width {
                out[y * 16 + x] = sample(x, y);
            }
        }
    };
    let whole = |x: usize, y: usize| source[index(x, y)];
    // Half positions to the right of and below a whole one.
    let half_x = |x: usize, y: usize| clip((six_tap(source, index(x, y), 1) + 16) >> 5);
    let half_y = |x: usize, y: usize| clip((six_tap(source, index(x, y), SOURCE_STRIDE) + 16) >> 5);

    // Quarter positions average the two nearest whole or half positions.
    let mut other = [0; 256];
    let is_quarter = match fraction {
        (0, 0) => {
            fill(&whole, out);
            false
        }
        (fx, 0) => {
            fill(&half_x, out);
            fill(&|x, y| whole(x + (fx as usize >> 1), y), &mut other);
            fx != 2
        }
        (0, fy) => {
            fill(&half_y, out);
            fill(&|x, y| whole(x, y + (fy as usize >> 1)), &mut other);
            fy != 2
        }
        (fx @ (1 | 3), fy @ (1 | 3)) => {
            fill(&|x, y| half_x(x, y + (fy as usize >> 1)), out);
            fill(&|x, y| half_y(x + (fx as usize >> 1), y), &mut other);
            true
        }
        (fx, fy) => {
            // The centre, filtered in both directions without rounding between.
            let mut rows = [0i16; SOURCE_STRIDE * SOURCE_STRIDE];
            for y in 0..height + MARGIN {
                for x in 0..width {
                    let at = y * SOURCE_STRIDE + x + 2;
                    rows[at] = six_tap(source, at, 1) as i16;
                }
            }
            let centre =
                |x: usize, y: usize| clip((six_tap(&rows, index(x, y), SOURCE_STRIDE) + 512) >> 10);
            fill(&centre, out);
            if fy != 2 {
                fill(&|x, y| half_x(x, y + (fy as usize >> 1)), &mut other);
            } else {
                fill(&|x, y| half_y(x + (fx as usize >> 1), y), &mut other);
            }
            (fx, fy) != (2, 2)
        }
    };
    if is_quarter {
        for (a, b) in out.iter_mut().zip(&other) {
            *a = a.midpoint(*b) + ((*a ^ b) & 1);
        }
    }
}

/// Bilinear chroma interpolation in eighths of a sample.
fn interpolate_chroma(source: &Source, area: Area, (fx, fy): (i32, i32), out: &mut Block) {
    let weights = [(8 - fx) * (8 - fy), fx * (8 - fy), (8 - fx) * fy, fx * fy];
    for y in 0..area.height {
        for x in 0..area.width {
            let at = y * SOURCE_STRIDE + x;
            let samples = [at, at + 1, at + SOURCE_STRIDE, at + SOURCE_STRIDE + 1];
            let sum: i32 = samples
                .iter()
                .zip(weights)
                .map(|(&i, weight)| i32::from(source[i]) * weight)
                .sum();
            out[y * 16 + x] = ((sum + 32) >> 6) as u8;
        }
    }
}
