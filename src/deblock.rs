//! The deblocking filter (clause 8.7) for progressive pictures.

use crate::picture::{Macroblock, Picture};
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

/// Filters every macroblock of the picture, in order of address. Missing
/// macroblocks are left alone, and so are the edges they share with others.
pub(crate) fn deblock(picture: &mut Picture) {
    for address in 0..picture.macroblocks.len() {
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
                *strengths = edge_strengths(other, current, direction, edge);
            }
        }
    }

    for plane in 0..3 {
        let is_chroma = plane != 0;
        let size = if is_chroma { 8 } else { 16 };
        let (origin, stride) = picture.origin(address, plane);
        let plane_qp = |qp: u8| match plane {
            0 => qp,
            _ => chroma_qp(qp, info.chroma_qp_index_offset[plane - 1]),
        };
        // Vertical edges from left to right, then horizontal ones downwards.
        for (direction, (across, along)) in [(1, stride), (stride, 1)].into_iter().enumerate() {
            for offset in (0..size).step_by(4) {
                // Chroma has the edges of the luma samples it belongs to.
                let edge = offset * 4 / size;
                let strengths = strengths[direction][edge];
                if strengths == [0; 4] {
                    continue;
                }
                let other_qp = if edge > 0 { qp } else { outer_qp[direction] };
                let average = (plane_qp(qp) + plane_qp(other_qp) + 1) >> 1;
                let Some(thresholds) = Thresholds::new(average, info.filter_offsets) else {
                    continue;
                };
                Edge {
                    start: origin + offset * across,
                    across,
                    along,
                    length: size,
                }
                .filter(
                    &mut picture.planes[plane],
                    &thresholds,
                    strengths,
                    is_chroma,
                );
            }
        }
    }
}

/// Derives bS for each quarter of an edge of `q` (clause 8.7.2.1). `p` is the
/// macroblock on the other side, which is `q` itself for inner edges.
/// Direction 0 stands for vertical edges and 1 for horizontal ones.
fn edge_strengths(p: &Macroblock, q: &Macroblock, direction: usize, edge: usize) -> [u8; 4] {
    if p.is_intra() || q.is_intra() {
        return [if edge == 0 { 4 } else { 3 }; 4];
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
        if has_levels(p, p_block) || has_levels(q, q_block) {
            return 2;
        }
        u8::from(motion_differs(p, p_block, q, q_block))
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
/// vectors at least a whole sample apart.
fn motion_differs(p: &Macroblock, p_block: usize, q: &Macroblock, q_block: usize) -> bool {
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
            p_pictures[a] != q_pictures[b] || v.x.abs_diff(w.x) >= 4 || v.y.abs_diff(w.y) >= 4
        })
    };
    differs(0) && differs(1)
}

/// The sample thresholds for an edge.
struct Thresholds {
    alpha: i32,
    beta: i32,
    tc0: [u8; 3],
}

impl Thresholds {
    /// `None` when they are zero, which turns the filter off.
    fn new(qp: u8, offsets: [i8; 2]) -> Option<Thresholds> {
        let [index_a, index_b] =
            offsets.map(|offset| (i32::from(qp) + i32::from(offset)).clamp(0, 51) as usize);
        let index_a = index_a.checked_sub(16)?;
        Some(Thresholds {
            alpha: ALPHA[index_a].into(),
            beta: BETA[index_b.checked_sub(16)?].into(),
            tc0: TC0[index_a],
        })
    }
}

/// An edge between two blocks, `length` samples long.
struct Edge {
    /// Index of the first sample after the edge, q0.
    start: usize,
    /// Step between samples across the edge.
    across: usize,
    /// Step between samples along the edge.
    along: usize,
    length: usize,
}

impl Edge {
    /// Filters the edge. `strengths` is the bS of each quarter of it.
    fn filter(
        &self,
        plane: &mut [u8],
        thresholds: &Thresholds,
        strengths: [u8; 4],
        is_chroma: bool,
    ) {
        let &Thresholds { alpha, beta, tc0 } = thresholds;
        for i in 0..self.length {
            let strength = strengths[i * 4 / self.length];
            if strength == 0 {
                continue;
            }
            let at = self.start + i * self.along;
            let q = |n: usize| i32::from(plane[at + n * self.across]);
            let p = |n: usize| i32::from(plane[at - (n + 1) * self.across]);
            let (p0, p1, q0, q1) = (p(0), p(1), q(0), q(1));
            if (p0 - q0).abs() >= alpha || (p1 - p0).abs() >= beta || (q1 - q0).abs() >= beta {
                continue;
            }
            // New values for q0, q1, q2 and p0, p1, p2.
            let mut new_q = [q0, q1, 0];
            let mut new_p = [p0, p1, 0];
            let mut count = 1;
            if is_chroma && strength == 4 {
                new_p[0] = (2 * p1 + p0 + q1 + 2) >> 2;
                new_q[0] = (2 * q1 + q0 + p1 + 2) >> 2;
            } else if is_chroma {
                let tc = i32::from(tc0[usize::from(strength) - 1]) + 1;
                let delta = ((4 * (q0 - p0) + p1 - q1 + 4) >> 3).clamp(-tc, tc);
                new_p[0] = (p0 + delta).clamp(0, 255);
                new_q[0] = (q0 - delta).clamp(0, 255);
            } else {
                let (p2, q2) = (p(2), q(2));
                let smooth_p = (p2 - p0).abs() < beta;
                let smooth_q = (q2 - q0).abs() < beta;
                if strength == 4 {
                    count = 3;
                    let small_step = (p0 - q0).abs() < (alpha >> 2) + 2;
                    let strong = |a0: i32, a1: i32, a2: i32, a3: i32, b0: i32, b1: i32| {
                        [
                            (a2 + 2 * a1 + 2 * a0 + 2 * b0 + b1 + 4) >> 3,
                            (a2 + a1 + a0 + b0 + 2) >> 2,
                            (2 * a3 + 3 * a2 + a1 + a0 + b0 + 4) >> 3,
                        ]
                    };
                    new_p = if smooth_p && small_step {
                        strong(p0, p1, p2, p(3), q0, q1)
                    } else {
                        [(2 * p1 + p0 + q1 + 2) >> 2, p1, p2]
                    };
                    new_q = if smooth_q && small_step {
                        strong(q0, q1, q2, q(3), p0, p1)
                    } else {
                        [(2 * q1 + q0 + p1 + 2) >> 2, q1, q2]
                    };
                } else {
                    count = 2;
                    let tc0 = i32::from(tc0[usize::from(strength) - 1]);
                    let tc = tc0 + i32::from(smooth_p) + i32::from(smooth_q);
                    let delta = ((4 * (q0 - p0) + p1 - q1 + 4) >> 3).clamp(-tc, tc);
                    new_p[0] = (p0 + delta).clamp(0, 255);
                    new_q[0] = (q0 - delta).clamp(0, 255);
                    let average = (p0 + q0 + 1) >> 1;
                    if smooth_p {
                        new_p[1] = p1 + ((p2 + average - 2 * p1) >> 1).clamp(-tc0, tc0);
                    }
                    if smooth_q {
                        new_q[1] = q1 + ((q2 + average - 2 * q1) >> 1).clamp(-tc0, tc0);
                    }
                }
            }
            for n in 0..count {
                plane[at + n * self.across] = new_q[n] as u8;
                plane[at - (n + 1) * self.across] = new_p[n] as u8;
            }
        }
    }
}
