//! The deblocking filter (clause 8.7) for frames without field
//! macroblocks, and for fields.

use crate::picture::{Macroblock, Picture};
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

/// Filters a row of macroblocks. The rows above it have to come first. Missing
/// macroblocks are left alone, and so are the edges they share with others.
///
/// This changes up to three lines above the row, and none below it.
pub(crate) fn deblock_row(picture: &mut Picture, row: usize) {
    let width = picture.width_in_mbs;
    for address in row * width..(row + 1) * width {
        deblock_macroblock(picture, address);
    }
}

fn deblock_macroblock(picture: &mut Picture, address: usize) {
    let width = picture.width_in_mbs;
    let current = &picture.macroblocks[address];
    let Some(slice) = current.slice else { return };
    let info = picture.slices[slice as usize];
    if info.disable_deblocking_filter_idc == 1 {
        return;
    }
    let is_field = picture.first_header.field_pic_flag;
    let qp = current.qp;
    // The macroblock across an outer edge, if that edge is to be filtered.
    let across = |exists: bool, distance: usize| {
        let other = &picture.macroblocks[address.checked_sub(distance).filter(|_| exists)?];
        let filtered = other.slice? == slice || info.disable_deblocking_filter_idc == 0;
        filtered.then_some(other)
    };
    let outer = [
        across(address % width > 0, 1),
        across(address >= width, width),
    ];
    let outer_qp = outer.map(|mb| mb.map_or(0, |mb| mb.qp));
    // bS of each quarter of the four edges in each direction.
    let mut strengths = [[[0; 4]; 4]; 2];
    for (direction, strengths) in strengths.iter_mut().enumerate() {
        for (edge, strengths) in strengths.iter_mut().enumerate() {
            if current.transform_8x8 && edge % 2 == 1 {
                // Not an edge between transform blocks. Chroma has none here.
                continue;
            }
            let other = if edge > 0 {
                Some(current)
            } else {
                outer[direction]
            };
            if let Some(other) = other {
                *strengths = edge_strengths(other, current, direction, edge, is_field);
            }
        }
    }

    for plane in 0..3 {
        let is_chroma = plane != 0;
        let size = if is_chroma { 8 } else { 16 };
        let (origin, stride) = picture.origin(address, plane);
        let depth = picture.bit_depths.of_plane(plane);
        let plane_qp = |qp: i8| match plane {
            0 => qp,
            _ => chroma_qp(qp, info.chroma_qp_index_offset[plane - 1], depth),
        };
        // Vertical edges from left to right, then horizontal ones downwards.
        for direction in 0..2 {
            for offset in (0..size).step_by(4) {
                // Chroma has the edges of the luma samples it belongs to.
                let edge = offset * 4 / size;
                let strengths = strengths[direction][edge];
                if strengths == [0; 4] {
                    continue;
                }
                let other_qp = if edge > 0 { qp } else { outer_qp[direction] };
                let average = (plane_qp(qp) + plane_qp(other_qp) + 1) >> 1;
                let Some(thresholds) = Thresholds::new(average, info.filter_offsets, depth) else {
                    continue;
                };
                let step = if direction == 0 { 1 } else { stride };
                let edge = Edge {
                    start: origin + offset * step,
                    stride,
                    is_vertical: direction == 0,
                };
                with_planes!(&mut picture.planes, planes => {
                    if is_chroma {
                        edge.filter::<_, 8, 4>(&mut planes[plane], &thresholds, strengths);
                    } else {
                        edge.filter::<_, 16, 8>(&mut planes[plane], &thresholds, strengths);
                    }
                });
            }
        }
    }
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
) -> [u8; 4] {
    if p.is_intra() || q.is_intra() {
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

/// An edge between two blocks.
struct Edge {
    /// Index of the first sample after the edge, q0.
    start: usize,
    stride: usize,
    /// Whether it lies between columns, not between rows.
    is_vertical: bool,
}

impl Edge {
    /// Filters `N` lines of samples across the edge. Of each line, `DEPTH`
    /// samples matter: 8 for luma and 4 for chroma, half of them on each side.
    /// `strengths` is the bS of each quarter of the edge.
    fn filter<S: Sample, const N: usize, const DEPTH: usize>(
        &self,
        plane: &mut [S],
        thresholds: &Thresholds,
        strengths: [u8; 4],
    ) {
        let &Thresholds {
            alpha,
            beta,
            tc0,
            depth,
        } = thresholds;
        let max = (1 << S::depth(depth)) - 1;
        let mut lines = self.load::<S, N, DEPTH>(plane);
        let edge = DEPTH / 2;
        let [p1, p0, q0, q1] = [edge - 2, edge - 1, edge, edge + 1].map(|n| lines[n]);
        // Which lines to filter: all bits are set for those.
        let mut mask = [0i16; N];
        for i in 0..N {
            let enabled = ((p0[i] - q0[i]).abs() < alpha)
                & ((p1[i] - p0[i]).abs() < beta)
                & ((q1[i] - q0[i]).abs() < beta);
            mask[i] = -i16::from(enabled);
        }
        for (mask, strength) in mask.chunks_exact_mut(N / 4).zip(strengths) {
            if strength == 0 {
                mask.fill(0);
            }
        }
        if mask == [0; N] {
            return;
        }
        // The edges of intra macroblocks are of strength 4 as a whole.
        let filtered = if strengths[0] == 4 {
            strong(&lines, alpha, beta)
        } else {
            let mut limits = [0; N];
            for (limits, strength) in limits.chunks_exact_mut(N / 4).zip(strengths) {
                if strength > 0 {
                    limits.fill(tc0[usize::from(strength) - 1]);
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
    fn load<S: Sample, const N: usize, const DEPTH: usize>(&self, plane: &[S]) -> Lines<N, DEPTH> {
        let mut lines = [[0; N]; DEPTH];
        if self.is_vertical {
            let rows = plane[self.start - DEPTH / 2..].chunks(self.stride);
            for (i, row) in rows.take(N).enumerate() {
                let row: &[S; DEPTH] = row.first_chunk().expect("samples on both sides");
                for n in 0..DEPTH {
                    lines[n][i] = row[n].to_i16();
                }
            }
        } else {
            let rows = plane[self.start - DEPTH / 2 * self.stride..].chunks(self.stride);
            for (line, row) in lines.iter_mut().zip(rows) {
                let row: &[S; N] = row.first_chunk().expect("a whole edge");
                *line = row.map(S::to_i16);
            }
        }
        lines
    }

    /// Writes back all but the outermost samples, which never change.
    #[inline(always)]
    fn store<S: Sample, const N: usize, const DEPTH: usize>(
        &self,
        plane: &mut [S],
        lines: &Lines<N, DEPTH>,
    ) {
        if self.is_vertical {
            let rows = plane[self.start - DEPTH / 2..].chunks_mut(self.stride);
            for (i, row) in rows.take(N).enumerate() {
                let row: &mut [S; DEPTH] = row.first_chunk_mut().expect("samples on both sides");
                for n in 1..DEPTH - 1 {
                    row[n] = S::from_i16(lines[n][i]);
                }
            }
        } else {
            let rows = plane[self.start - DEPTH / 2 * self.stride..].chunks_mut(self.stride);
            for (line, row) in lines.iter().zip(rows).skip(1).take(DEPTH - 2) {
                let row: &mut [S; N] = row.first_chunk_mut().expect("a whole edge");
                *row = line.map(S::from_i16);
            }
        }
    }
}

/// Samples of `N` lines from the last `p` sample over the edge to the last `q`
/// sample. The loops over the lines have a fixed length and nothing in them
/// branches, so that the compiler can use vector instructions.
type Lines<const N: usize, const DEPTH: usize> = [[i16; N]; DEPTH];

/// The filter for bS below 4 (clause 8.7.2.3), with tC0 for each line
/// and the largest sample value.
#[inline(always)]
fn weak<const N: usize, const DEPTH: usize>(
    lines: &Lines<N, DEPTH>,
    beta: i16,
    tc0: &[i16; N],
    max: i16,
) -> Lines<N, DEPTH> {
    let edge = DEPTH / 2;
    let [p1, p0, q0, q1] = [edge - 2, edge - 1, edge, edge + 1].map(|n| lines[n]);
    let mut out = *lines;
    let mut tc = tc0.map(|tc0| tc0 + 1);
    if DEPTH == 8 {
        let mut average = [0; N];
        for i in 0..N {
            average[i] = (p0[i] + q0[i] + 1) >> 1;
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
        let delta = (4 * (q0[i] - p0[i]) + p1[i] - q1[i] + 4) >> 3;
        let delta = delta.max(-tc[i]).min(tc[i]);
        out[edge - 1][i] = (p0[i] + delta).clamp(0, max);
        out[edge][i] = (q0[i] - delta).clamp(0, max);
    }
    out
}

/// Filters the samples `a1` where the side is smooth, and returns a mask of
/// where that is.
#[inline(always)]
fn smooth<const N: usize>(
    a1: &mut [i16; N],
    a2: &[i16; N],
    a0: &[i16; N],
    average: &[i16; N],
    beta: i16,
    tc0: &[i16; N],
) -> [i16; N] {
    let mut mask = [0; N];
    for i in 0..N {
        mask[i] = -i16::from((a2[i] - a0[i]).abs() < beta);
        let delta = (a2[i] + average[i] - 2 * a1[i]) >> 1;
        a1[i] += delta.max(-tc0[i]).min(tc0[i]) & mask[i];
    }
    mask
}

/// The filter for bS 4 (clause 8.7.2.4).
#[inline(always)]
fn strong<const N: usize, const DEPTH: usize>(
    lines: &Lines<N, DEPTH>,
    alpha: i16,
    beta: i16,
) -> Lines<N, DEPTH> {
    let mut out = *lines;
    // From the edge to the outside: first p, then q.
    let edge = DEPTH / 2;
    let sides: [[usize; 4]; 2] = [
        [0, 1, 2, 3].map(|n| edge - 1 - n.min(edge - 1)),
        [0, 1, 2, 3].map(|n| edge + n.min(edge - 1)),
    ];
    for (a, b) in [(sides[0], sides[1]), (sides[1], sides[0])] {
        let [a0, a1, a2, a3] = a.map(|n| lines[n]);
        let [b0, b1, ..] = b.map(|n| lines[n]);
        let mut short = [0; N];
        for i in 0..N {
            short[i] = (2 * a1[i] + a0[i] + b1[i] + 2) >> 2;
        }
        out[a[0]] = short;
        if DEPTH < 8 {
            continue;
        }
        for i in 0..N {
            let is_smooth =
                ((a0[i] - b0[i]).abs() < (alpha >> 2) + 2) & ((a2[i] - a0[i]).abs() < beta);
            let mask = -i16::from(is_smooth);
            let new = [
                (a2[i] + 2 * a1[i] + 2 * a0[i] + 2 * b0[i] + b1[i] + 4) >> 3,
                (a2[i] + a1[i] + a0[i] + b0[i] + 2) >> 2,
                (2 * a3[i] + 3 * a2[i] + a1[i] + a0[i] + b0[i] + 4) >> 3,
            ];
            out[a[0]][i] = (new[0] & mask) | (short[i] & !mask);
            out[a[1]][i] = (new[1] & mask) | (a1[i] & !mask);
            out[a[2]][i] = (new[2] & mask) | (a2[i] & !mask);
        }
    }
    out
}
