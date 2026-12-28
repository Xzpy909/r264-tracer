//! The deblocking filter (clause 8.7).

use std::ops::{Add, BitAnd, BitOr, Neg, Not, Shl, Shr, Sub};

use crate::frame::ChromaFormat;
use crate::picture::{Kind, Macroblock, Picture, SliceInfo};
use crate::sample::{Sample, with_planes};
use crate::transform::chroma_qp;

/// Table 8-16, alpha, from indexA 16. Below that the filter is off.
const ALPHA: [u8; 36] = [
    4, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 17, 20, 22, 25, 28, 32, 36, 40, 45, 50, 56, 63, 71, 80,
    90, 101, 113, 127, 144, 162, 182, 203, 226, 255, 255,
];

/// Table 8-16, beta, from indexB 16. Below that the filter is off.
const BETA: [u8; 36] = [
    2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14,
    15, 15, 16, 16, 17, 17, 18, 18,
];

/// Table 8-17: tC0 for bS 1 to 3, from indexA 16.
const TC0: [[u8; 3]; 36] = [
    [0, 0, 0],
    [0, 0, 1],
    [0, 0, 1],
    [0, 0, 1],
    [0, 0, 1],
    [0, 1, 1],
    [0, 1, 1],
    [1, 1, 1],
    [1, 1, 1],
    [1, 1, 1],
    [1, 1, 1],
    [1, 1, 2],
    [1, 1, 2],
    [1, 1, 2],
    [1, 1, 2],
    [1, 2, 3],
    [1, 2, 3],
    [2, 2, 3],
    [2, 2, 4],
    [2, 3, 4],
    [2, 3, 4],
    [3, 3, 5],
    [3, 4, 6],
    [3, 4, 6],
    [4, 5, 7],
    [4, 5, 8],
    [4, 6, 9],
    [5, 7, 10],
    [6, 8, 11],
    [6, 8, 13],
    [7, 10, 14],
    [8, 11, 16],
    [9, 12, 18],
    [10, 13, 20],
    [11, 15, 23],
    [13, 17, 25],
];

/// Filters a row of macroblocks, or two rows if there are pairs. The rows above
/// have to come first. Missing macroblocks are left alone, and so are the edges
/// they share with others.
///
/// This changes up to three lines above the row, or in each field above the two
/// rows, and none below.
pub(crate) fn deblock_rows(picture: &mut Picture, row: usize) {
    deblock_rows_with(picture, row, Rules::default());
}

fn deblock_rows_with(picture: &mut Picture, row: usize, rules: Rules) {
    let width = picture.width_in_mbs;
    for address in row * width..(row + 1) * width {
        deblock_macroblock(picture, address, rules);
        if picture.has_pairs {
            deblock_macroblock(picture, address + width, rules);
        }
    }
}

/// What is different in SVC streams (clause G.8.7). `total_coeff` of inter
/// macroblocks then has to tell where their residual is not zero.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Rules {
    /// Whether the picture is only filtered to predict a larger one from it, for
    /// which nothing but intra macroblocks matters.
    pub is_for_prediction: bool,
    /// Whether macroblocks of kind [`Kind::IntraBase`] come from a smaller
    /// picture, which was filtered before.
    pub is_enlarged: bool,
    /// Whether this is the second pass, for the edges between slices that waited
    /// for all others.
    is_second_pass: bool,
}

/// Filters a whole picture of an SVC stream.
pub(crate) fn deblock_layer(picture: &mut Picture, rules: Rules) {
    let step = 1 + usize::from(picture.has_pairs);
    let rows = picture.macroblocks.len() / picture.width_in_mbs;
    let has_second_pass = picture
        .slices
        .iter()
        .any(|slice| matches!(slice.disable_deblocking_filter_idc, 3 | 6));
    for is_second_pass in [false, true] {
        if is_second_pass && !has_second_pass {
            continue;
        }
        let rules = Rules {
            is_second_pass,
            ..rules
        };
        for row in (0..rows).step_by(step) {
            deblock_rows_with(picture, row, rules);
        }
    }
}

/// The edge between a macroblock and one beside or above it.
#[derive(Clone, Copy)]
struct Outer {
    /// bS of each quarter.
    strengths: [u8; 4],
    /// `QPY` of the other macroblock.
    qp: i8,
}

/// What there is to filter on one of the outer edges of a macroblock.
#[derive(Clone, Copy)]
enum Side {
    /// `None` if the edge is not to be filtered.
    One(Option<Outer>),
    /// Between a pair of frame macroblocks and one of field macroblocks there
    /// can be two on the other side.
    Two([Option<Outer>; 2]),
}

impl Side {
    fn new(
        picture: &Picture,
        address: usize,
        info: SliceInfo,
        direction: usize,
        is_field: bool,
        rules: Rules,
    ) -> Side {
        let width = picture.width_in_mbs;
        let current = &picture.macroblocks[address];
        let other = |address: usize| {
            let other = &picture.macroblocks[address];
            let is_same = other.slice? == current.slice?;
            let is_filtered = match info.disable_deblocking_filter_idc {
                0 | 4 => true,
                3 | 6 => is_same != rules.is_second_pass,
                _ => is_same,
            };
            is_filtered.then_some(other)
        };
        let alike = |address: usize| {
            other(address).map(|other| Outer {
                strengths: edge_strengths(other, current, direction, 0, is_field, rules),
                qp: other.qp,
            })
        };
        let mixed = |address: usize, blocks: &dyn Fn(usize) -> (usize, usize)| {
            other(address).map(|other| Outer {
                strengths: mixed_edge_strengths(other, current, direction, blocks, rules),
                qp: other.qp,
            })
        };

        let is_at_border = match direction {
            0 => address % width == 0,
            _ => address < width << usize::from(picture.has_pairs && current.is_field),
        };
        if is_at_border {
            return Side::One(None);
        }
        let half = if picture.has_pairs {
            address / width % 2
        } else {
            0
        };
        let distance = if direction == 0 { 1 } else { width };
        // The upper macroblock of the pair on the other side, or the lower one
        // of the pair above.
        let first = match direction {
            0 => address - half * width - 1,
            _ if current.is_field => address - (half + 1) * width,
            _ => address - width,
        };
        if picture.macroblocks[first].is_field == current.is_field {
            let distance = match current.is_field && direction == 1 {
                true => 2 * width,
                false => distance,
            };
            return Side::One(alike(address - distance));
        }
        match (direction, current.is_field) {
            // Each half of a field macroblock is beside one frame macroblock,
            // but only half as high.
            (0, true) => Side::Two([0, 1].map(|n| {
                let blocks = |i: usize| (i * 4 + 3, (2 * n + i / 2) * 4);
                mixed(first + n * width, &blocks)
            })),
            // The lines of a frame macroblock belong to both fields in turn.
            (0, false) => Side::Two([0, 1].map(|n| {
                let blocks = |i: usize| ((2 * half + i / 2) * 4 + 3, i * 4);
                mixed(first + n * width, &blocks)
            })),
            (_, true) => Side::One(mixed(first, &|i| (12 + i, i))),
            // Both fields have their own edge.
            (_, false) => Side::Two([1, 0].map(|n| mixed(first - n * width, &|i| (12 + i, i)))),
        }
    }
}

fn deblock_macroblock(picture: &mut Picture, address: usize, rules: Rules) {
    let current = &picture.macroblocks[address];
    let Some(slice) = current.slice else { return };
    let info = picture.slices[slice as usize];
    let has_second_pass = matches!(info.disable_deblocking_filter_idc, 3 | 6);
    if info.disable_deblocking_filter_idc == 1
        || (rules.is_second_pass && !has_second_pass)
        || (rules.is_for_prediction && !current.is_intra())
    {
        return;
    }
    let in_field = current.is_field;
    let is_field = picture.first_header.field_pic_flag || in_field;
    let qp = current.qp;
    let transform_8x8 = current.transform_8x8;
    let is_422 = picture.format.chroma == ChromaFormat::Yuv422;
    let sides =
        [0, 1].map(|direction| Side::new(picture, address, info, direction, is_field, rules));
    // bS of each quarter of the inner edges in each direction.
    let mut inner = [[[0; 4]; 4]; 2];
    for (direction, strengths) in inner.iter_mut().enumerate() {
        if rules.is_second_pass {
            break;
        }
        for (edge, strengths) in strengths.iter_mut().enumerate().skip(1) {
            // With the 8x8 transform, the others are not between transform
            // blocks of luma, but rows of chroma blocks in 4:2:2 meet there.
            let is_chroma_edge = direction == 1 && is_422;
            if !current.transform_8x8 || edge % 2 == 0 || is_chroma_edge {
                *strengths = edge_strengths(current, current, direction, edge, is_field, rules);
            }
        }
    }

    // The other values leave chroma alone.
    let planes = match info.disable_deblocking_filter_idc {
        0..4 => 3,
        _ => 1,
    };
    for plane in 0..planes {
        let (width, height) = picture.format.macroblock_size(plane);
        let (origin, stride) = picture.lines_of(address, plane);
        let depth = picture.format.depth(plane);
        let is_like_luma = picture.format.is_like_luma(plane);
        let plane_qp = |qp: i8| match plane {
            0 => qp,
            _ => chroma_qp(qp, info.chroma_qp_index_offset[plane - 1], depth),
        };
        let mut filter = |edge: Edge, outer: Outer| {
            if outer.strengths == [0; 4] {
                return;
            }
            let average = (plane_qp(qp) + plane_qp(outer.qp) + 1) >> 1;
            let Some(thresholds) = Thresholds::new(average, info.filter_offsets, depth) else {
                return;
            };
            with_planes!(&mut picture.planes, planes => {
                let samples = &mut planes[plane];
                edge.filter_any(samples, is_like_luma, &thresholds, outer.strengths);
            });
        };
        // Vertical edges from left to right, then horizontal ones downwards.
        for (direction, side) in sides.into_iter().enumerate() {
            let is_vertical = direction == 0;
            let (length, size) = match is_vertical {
                true => (height, width),
                false => (width, height),
            };
            let whole = Edge {
                start: origin,
                stride,
                is_vertical,
                length,
            };
            match side {
                Side::One(outer) => {
                    if let Some(outer) = outer {
                        filter(whole, outer);
                    }
                }
                Side::Two(outer) => {
                    for (n, outer) in outer.into_iter().enumerate() {
                        let Some(outer) = outer else { continue };
                        // One half after the other or every second line.
                        let (first_line, step) = if in_field {
                            (n * height / 2, 1)
                        } else {
                            (n, 2)
                        };
                        let edge = Edge {
                            start: origin + first_line * stride,
                            stride: step * stride,
                            is_vertical,
                            length: if is_vertical { length / 2 } else { length },
                        };
                        filter(edge, outer);
                    }
                }
            }
            for offset in (4..size).step_by(4) {
                if is_like_luma && transform_8x8 && offset % 8 != 0 {
                    continue;
                }
                // Chroma has the edges of the luma samples it belongs to.
                let strengths = inner[direction][offset * 4 / size];
                let step = if is_vertical { 1 } else { stride };
                let edge = Edge {
                    start: origin + offset * step,
                    ..whole
                };
                filter(edge, Outer { strengths, qp });
            }
        }
    }
}

/// The same as [`edge_strengths`] for an outer edge between a field and a frame
/// macroblock. `blocks` tells which blocks of them lie at each quarter.
fn mixed_edge_strengths(
    p: &Macroblock,
    q: &Macroblock,
    direction: usize,
    blocks: &dyn Fn(usize) -> (usize, usize),
    rules: Rules,
) -> [u8; 4] {
    if let Some(special) = Special::new(p, q, rules) {
        return special.strengths(p, q, direction == 0, blocks);
    }
    if [p, q].iter().any(|mb| mb.is_intra() || mb.is_switching) {
        return [if direction == 0 { 4 } else { 3 }; 4];
    }
    std::array::from_fn(|i| {
        let (p_block, q_block) = blocks(i);
        1 + u8::from(has_levels(p, p_block) || has_levels(q, q_block))
    })
}

/// Derives bS for each quarter of an edge of `q` (clause 8.7.2.1). `p` is the
/// macroblock on the other side, which is `q` itself for inner edges.
/// Direction 0 stands for vertical edges and 1 for horizontal ones.
fn edge_strengths(
    p: &Macroblock,
    q: &Macroblock,
    direction: usize,
    edge: usize,
    is_field: bool,
    rules: Rules,
) -> [u8; 4] {
    if let Some(special) = Special::new(p, q, rules) {
        let blocks = |i: usize| match direction {
            0 => (i * 4 + (edge + 3) % 4, i * 4 + edge),
            _ => ((edge + 3) % 4 * 4 + i, edge * 4 + i),
        };
        return special.strengths(p, q, direction == 0 || !is_field, &blocks);
    }
    if [p, q].iter().any(|mb| mb.is_intra() || mb.is_switching) {
        let is_strong = edge == 0 && !(is_field && direction == 1);
        return [if is_strong { 4 } else { 3 }; 4];
    }
    // A whole sample of a frame.
    let limits = [4, if is_field { 2 } else { 4 }];
    // Most macroblocks need no look at each block.
    let is_coded = |mb: &Macroblock| mb.coded_block_pattern & 15 != 0;
    let is_coded = is_coded(p) || is_coded(q);
    let is_uniform = p.is_uniform && q.is_uniform;
    let motion = is_uniform && edge == 0 && motion_differs(p, 0, q, 0, limits);
    if is_uniform && !is_coded {
        return [motion.into(); 4];
    }
    std::array::from_fn(|i| {
        let block = |edge: usize| {
            if direction == 0 {
                i * 4 + edge
            } else {
                edge * 4 + i
            }
        };
        let (p_block, q_block) = (block((edge + 3) % 4), block(edge));
        if is_coded && (has_levels(p, p_block) || has_levels(q, q_block)) {
            return 2;
        }
        let differs = match is_uniform {
            true => motion,
            false => motion_differs(p, p_block, q, q_block, limits),
        };
        differs.into()
    })
}

/// Edges for which SVC streams have rules of their own (clause G.8.7.4.3).
enum Special {
    /// Beside an inter macroblock, which has no samples yet.
    WithoutSamples,
    /// Between a macroblock from a smaller picture and another intra macroblock.
    WithIntra,
    WithInter,
    BothEnlarged,
}

impl Special {
    #[inline]
    fn new(p: &Macroblock, q: &Macroblock, rules: Rules) -> Option<Special> {
        if rules == Rules::default() {
            return None;
        }
        if rules.is_for_prediction && !p.is_intra() {
            return Some(Special::WithoutSamples);
        }
        let [is_p_enlarged, is_q_enlarged] =
            [p, q].map(|mb| rules.is_enlarged && mb.kind == Kind::IntraBase);
        match (is_p_enlarged, is_q_enlarged) {
            (false, false) => None,
            (true, true) => Some(Special::BothEnlarged),
            _ if p.is_intra() && q.is_intra() => Some(Special::WithIntra),
            _ => Some(Special::WithInter),
        }
    }

    fn strengths(
        self,
        p: &Macroblock,
        q: &Macroblock,
        can_be_strong: bool,
        blocks: &dyn Fn(usize) -> (usize, usize),
    ) -> [u8; 4] {
        let is_coded = |mb: &Macroblock, block: usize, is_inter: bool| {
            mb.is_intra() != is_inter && has_levels(mb, block)
        };
        let any_coded = |i: usize, is_inter: bool| {
            let (p_block, q_block) = blocks(i);
            is_coded(p, p_block, is_inter) || is_coded(q, q_block, is_inter)
        };
        match self {
            Special::WithoutSamples => [0; 4],
            Special::WithIntra => [if can_be_strong { 4 } else { 3 }; 4],
            Special::WithInter => std::array::from_fn(|i| 1 + u8::from(any_coded(i, true))),
            Special::BothEnlarged => std::array::from_fn(|i| any_coded(i, false).into()),
        }
    }
}

/// Whether the transform block that a 4x4 block belongs to has levels.
fn has_levels(mb: &Macroblock, block: usize) -> bool {
    if mb.transform_8x8 {
        let first = block & 0b1010;
        [0, 1, 4, 5].iter().any(|i| mb.total_coeff[first + i] > 0)
    } else {
        mb.total_coeff[block] > 0
    }
}

/// Whether two inter blocks are predicted from different pictures or with
/// vectors that are at least `limits` apart, in quarters of a sample.
fn motion_differs(
    p: &Macroblock,
    p_block: usize,
    q: &Macroblock,
    q_block: usize,
    limits: [u16; 2],
) -> bool {
    let pictures = |mb: &Macroblock, block: usize| {
        let block = block / 8 * 2 + block % 4 / 2;
        [0, 1].map(|list| (mb.ref_idx[list][block] >= 0).then_some(mb.ref_ids[list][block]))
    };
    let (p_pictures, q_pictures) = (pictures(p, p_block), pictures(q, q_block));
    // Compares list 0 of one block with list `other` of the other one. The
    // vectors of unused lists are zero.
    let differs = |other: usize| {
        [(0, other), (1, 1 - other)].into_iter().any(|(a, b)| {
            let (v, w) = (p.vectors[a][p_block], q.vectors[b][q_block]);
            p_pictures[a] != q_pictures[b]
                || v.x.abs_diff(w.x) >= limits[0]
                || v.y.abs_diff(w.y) >= limits[1]
        })
    };
    differs(0) && differs(1)
}

/// The sample thresholds for an edge.
struct Thresholds {
    alpha: i16,
    beta: i16,
    tc0: [i16; 3],
    /// Bits per sample.
    depth: u8,
}

impl Thresholds {
    /// `None` when they are zero, which turns the filter off.
    fn new(qp: i8, offsets: [i8; 2], depth: u8) -> Option<Thresholds> {
        let [index_a, index_b] =
            offsets.map(|offset| (i32::from(qp) + i32::from(offset)).clamp(0, 51) as usize);
        let index_a = index_a.checked_sub(16)?;
        // The tables are for 8 bits.
        let scale = |threshold: u8| i16::from(threshold) << (depth - 8);
        Some(Thresholds {
            alpha: scale(ALPHA[index_a]),
            beta: scale(BETA[index_b.checked_sub(16)?]),
            tc0: TC0[index_a].map(scale),
            depth,
        })
    }
}

/// A type for calculating with samples.
trait Number:
    Copy
    + Default
    + Ord
    + From<i16>
    + Add<Output = Self>
    + Sub<Output = Self>
    + Neg<Output = Self>
    + Shl<u8, Output = Self>
    + Shr<u8, Output = Self>
    + BitAnd<Output = Self>
    + BitOr<Output = Self>
    + Not<Output = Self>
{
    fn load<S: Sample>(sample: S) -> Self;

    fn store<S: Sample>(self) -> S;

    fn abs(self) -> Self;

    /// All bits are set for true.
    fn mask(value: bool) -> Self;
}

macro_rules! number {
    ($type:ty) => {
        impl Number for $type {
            #[inline(always)]
            fn load<S: Sample>(sample: S) -> $type {
                Into::<i32>::into(sample) as $type
            }

            #[inline(always)]
            fn store<S: Sample>(self) -> S {
                S::truncate(self.into())
            }

            #[inline(always)]
            fn abs(self) -> $type {
                self.abs()
            }

            #[inline(always)]
            fn mask(value: bool) -> $type {
                -<$type>::from(value)
            }
        }
    };
}

number!(i16);
number!(i32);

/// An edge between two blocks.
#[derive(Clone, Copy)]
struct Edge {
    /// Index of the first sample after the edge, q0.
    start: usize,
    stride: usize,
    /// Whether it lies between columns, not between rows.
    is_vertical: bool,
    /// In samples. It can be half as long as the side of the macroblock.
    length: usize,
}

impl Edge {
    /// Filters the edge in a plane that is luma, or coded like it, or not.
    #[inline(always)]
    fn filter_any<S: Sample>(
        &self,
        plane: &mut [S],
        is_like_luma: bool,
        thresholds: &Thresholds,
        strengths: [u8; 4],
    ) {
        // Small numbers are faster, and have room for up to 12 bits.
        if S::depth(thresholds.depth) > 12 {
            self.filter_with::<_, i32>(plane, is_like_luma, thresholds, strengths);
        } else {
            self.filter_with::<_, i16>(plane, is_like_luma, thresholds, strengths);
        }
    }

    #[inline(always)]
    fn filter_with<S: Sample, T: Number>(
        &self,
        plane: &mut [S],
        is_like_luma: bool,
        thresholds: &Thresholds,
        strengths: [u8; 4],
    ) {
        match (is_like_luma, self.length) {
            (true, 16) => self.filter::<_, T, 16, 8>(plane, thresholds, strengths),
            (true, _) => self.filter::<_, T, 8, 8>(plane, thresholds, strengths),
            (_, 16) => self.filter::<_, T, 16, 4>(plane, thresholds, strengths),
            (_, 8) => self.filter::<_, T, 8, 4>(plane, thresholds, strengths),
            _ => self.filter::<_, T, 4, 4>(plane, thresholds, strengths),
        }
    }

    /// Filters `N` lines of samples across the edge. Of each line, `DEPTH`
    /// samples matter: 8 for luma and 4 for chroma, half of them on each side.
    /// `strengths` is the bS of each quarter of the edge.
    fn filter<S: Sample, T: Number, const N: usize, const DEPTH: usize>(
        &self,
        plane: &mut [S],
        thresholds: &Thresholds,
        strengths: [u8; 4],
    ) {
        let [alpha, beta] = [thresholds.alpha, thresholds.beta].map(T::from);
        let max = T::from(((1 << S::depth(thresholds.depth)) - 1) as i16);
        let mut lines = self.load::<S, T, N, DEPTH>(plane);
        let edge = DEPTH / 2;
        let [p1, p0, q0, q1] = [edge - 2, edge - 1, edge, edge + 1].map(|n| lines[n]);
        // Which lines to filter: all bits are set for those.
        let mut mask = [T::default(); N];
        for i in 0..N {
            let enabled = ((p0[i] - q0[i]).abs() < alpha)
                & ((p1[i] - p0[i]).abs() < beta)
                & ((q1[i] - q0[i]).abs() < beta);
            mask[i] = T::mask(enabled);
        }
        for (mask, strength) in mask.chunks_exact_mut(N / 4).zip(strengths) {
            if strength == 0 {
                mask.fill(T::default());
            }
        }
        if mask == [T::default(); N] {
            return;
        }
        // The edges of intra macroblocks are of strength 4 as a whole.
        let filtered = if strengths[0] == 4 {
            strong(&lines, alpha, beta)
        } else {
            let mut limits = [T::default(); N];
            for (limits, strength) in limits.chunks_exact_mut(N / 4).zip(strengths) {
                if strength > 0 {
                    limits.fill(thresholds.tc0[usize::from(strength) - 1].into());
                }
            }
            weak(&lines, beta, &limits, max)
        };
        for (line, new) in lines.iter_mut().zip(&filtered) {
            for i in 0..N {
                line[i] = (new[i] & mask[i]) | (line[i] & !mask[i]);
            }
        }
        self.store(plane, &lines);
    }

    /// The samples of `N` lines, with those of the same distance from the edge
    /// next to each other.
    #[inline(always)]
    fn load<S: Sample, T: Number, const N: usize, const DEPTH: usize>(
        &self,
        plane: &[S],
    ) -> Lines<T, N, DEPTH> {
        let mut lines = [[T::default(); N]; DEPTH];
        if self.is_vertical {
            let rows = plane[self.start - DEPTH / 2..].chunks(self.stride);
            for (i, row) in rows.take(N).enumerate() {
                let row: &[S; DEPTH] = row.first_chunk().expect("samples on both sides");
                for n in 0..DEPTH {
                    lines[n][i] = T::load(row[n]);
                }
            }
        } else {
            let rows = plane[self.start - DEPTH / 2 * self.stride..].chunks(self.stride);
            for (line, row) in lines.iter_mut().zip(rows) {
                let row: &[S; N] = row.first_chunk().expect("a whole edge");
                *line = row.map(T::load);
            }
        }
        lines
    }

    /// Writes back all but the outermost samples, which never change.
    #[inline(always)]
    fn store<S: Sample, T: Number, const N: usize, const DEPTH: usize>(
        &self,
        plane: &mut [S],
        lines: &Lines<T, N, DEPTH>,
    ) {
        if self.is_vertical {
            let rows = plane[self.start - DEPTH / 2..].chunks_mut(self.stride);
            for (i, row) in rows.take(N).enumerate() {
                let row: &mut [S; DEPTH] = row.first_chunk_mut().expect("samples on both sides");
                for n in 1..DEPTH - 1 {
                    row[n] = lines[n][i].store();
                }
            }
        } else {
            let rows = plane[self.start - DEPTH / 2 * self.stride..].chunks_mut(self.stride);
            for (line, row) in lines.iter().zip(rows).skip(1).take(DEPTH - 2) {
                let row: &mut [S; N] = row.first_chunk_mut().expect("a whole edge");
                *row = line.map(T::store);
            }
        }
    }
}

/// Samples of `N` lines from the last `p` sample over the edge to the last `q`
/// sample. The loops over the lines have a fixed length and nothing in them
/// branches, so that the compiler can use vector instructions.
type Lines<T, const N: usize, const DEPTH: usize> = [[T; N]; DEPTH];

/// The filter for bS below 4 (clause 8.7.2.3), with tC0 for each line
/// and the largest sample value.
#[inline(always)]
fn weak<T: Number, const N: usize, const DEPTH: usize>(
    lines: &Lines<T, N, DEPTH>,
    beta: T,
    tc0: &[T; N],
    max: T,
) -> Lines<T, N, DEPTH> {
    let edge = DEPTH / 2;
    let [p1, p0, q0, q1] = [edge - 2, edge - 1, edge, edge + 1].map(|n| lines[n]);
    let mut out = *lines;
    let [one, four] = [1, 4].map(T::from);
    let mut tc = tc0.map(|tc0| tc0 + one);
    if DEPTH == 8 {
        let mut average = [T::default(); N];
        for i in 0..N {
            average[i] = (p0[i] + q0[i] + one) >> 1;
        }
        let smooth_p = smooth(
            &mut out[edge - 2],
            &lines[edge - 3],
            &p0,
            &average,
            beta,
            tc0,
        );
        let smooth_q = smooth(
            &mut out[edge + 1],
            &lines[edge + 2],
            &q0,
            &average,
            beta,
            tc0,
        );
        for i in 0..N {
            // The masks are -1 for true.
            tc[i] = tc0[i] - smooth_p[i] - smooth_q[i];
        }
    }
    for i in 0..N {
        let delta = (((q0[i] - p0[i]) << 2) + p1[i] - q1[i] + four) >> 3;
        let delta = delta.max(-tc[i]).min(tc[i]);
        out[edge - 1][i] = (p0[i] + delta).clamp(T::default(), max);
        out[edge][i] = (q0[i] - delta).clamp(T::default(), max);
    }
    out
}

/// Filters the samples `a1` where the side is smooth, and returns a mask of
/// where that is.
#[inline(always)]
fn smooth<T: Number, const N: usize>(
    a1: &mut [T; N],
    a2: &[T; N],
    a0: &[T; N],
    average: &[T; N],
    beta: T,
    tc0: &[T; N],
) -> [T; N] {
    let mut mask = [T::default(); N];
    for i in 0..N {
        mask[i] = T::mask((a2[i] - a0[i]).abs() < beta);
        let delta = (a2[i] + average[i] - (a1[i] << 1)) >> 1;
        a1[i] = a1[i] + (delta.max(-tc0[i]).min(tc0[i]) & mask[i]);
    }
    mask
}

/// The filter for bS 4 (clause 8.7.2.4).
#[inline(always)]
fn strong<T: Number, const N: usize, const DEPTH: usize>(
    lines: &Lines<T, N, DEPTH>,
    alpha: T,
    beta: T,
) -> Lines<T, N, DEPTH> {
    let mut out = *lines;
    let [two, four] = [2, 4].map(T::from);
    // From the edge to the outside: first p, then q.
    let edge = DEPTH / 2;
    let sides: [[usize; 4]; 2] = [
        [0, 1, 2, 3].map(|n| edge - 1 - n.min(edge - 1)),
        [0, 1, 2, 3].map(|n| edge + n.min(edge - 1)),
    ];
    for (a, b) in [(sides[0], sides[1]), (sides[1], sides[0])] {
        let [a0, a1, a2, a3] = a.map(|n| lines[n]);
        let [b0, b1, ..] = b.map(|n| lines[n]);
        let mut short = [T::default(); N];
        for i in 0..N {
            short[i] = ((a1[i] << 1) + a0[i] + b1[i] + two) >> 2;
        }
        out[a[0]] = short;
        if DEPTH < 8 {
            continue;
        }
        for i in 0..N {
            let is_smooth =
                ((a0[i] - b0[i]).abs() < (alpha >> 2) + two) & ((a2[i] - a0[i]).abs() < beta);
            let mask = T::mask(is_smooth);
            let new = [
                (a2[i] + ((a1[i] + a0[i] + b0[i]) << 1) + b1[i] + four) >> 3,
                (a2[i] + a1[i] + a0[i] + b0[i] + two) >> 2,
                (((a3[i] + a2[i]) << 1) + a2[i] + a1[i] + a0[i] + b0[i] + four) >> 3,
            ];
            out[a[0]][i] = (new[0] & mask) | (short[i] & !mask);
            out[a[1]][i] = (new[1] & mask) | (a1[i] & !mask);
            out[a[2]][i] = (new[2] & mask) | (a2[i] & !mask);
        }
    }
    out
}
