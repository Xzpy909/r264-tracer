//! Fills in macroblocks that were lost. The specification leaves open how.

use crate::dpb::Reference;
use crate::inter::{self, Area, Lines, MotionVector};
use crate::picture::{Macroblock, Picture};
use crate::sample::{Sample, with_planes};
use crate::shared::View;

/// Mean difference per sample above which a picture without inter prediction
/// is taken for a new scene.
const NEW_SCENE: u64 = 24;

/// Conceals the missing macroblocks of a picture.
///
/// They are taken from other pictures, with motion like that around them.
/// `references` are the pictures there are, the nearest one first. Without a
/// picture that looks similar, the samples around the macroblock are spread
/// over it.
pub(crate) fn conceal(picture: &mut Picture, references: &[Reference]) {
    let is_missing = |mb: &Macroblock| mb.slice.is_none();
    if !picture.macroblocks.iter().any(is_missing) {
        return;
    }
    let mut is_known: Vec<_> = picture
        .macroblocks
        .iter()
        .map(|mb| !is_missing(mb))
        .collect();
    if picture.has_pairs {
        complete_pairs(picture, &mut is_known);
    }
    let references = match references.first() {
        Some(nearest) if !is_new_scene(picture, &nearest.view) => references,
        _ => &[],
    };
    for address in 0..is_known.len() {
        if !is_known[address] {
            let around = Around::new(picture, &is_known, address);
            if references.is_empty() {
                spread(picture, address, &around);
            } else {
                copy(picture, address, &around, references);
            }
            is_known[address] = true;
        }
    }
}

/// Where a pair has only one of two field macroblocks, fills in the lines of the
/// other with copies of those next to them. After that, no missing macroblock
/// is a field macroblock.
fn complete_pairs(picture: &mut Picture, is_known: &mut [bool]) {
    let width = picture.width_in_mbs;
    for top in (0..is_known.len()).filter(|address| address / width % 2 == 0) {
        let (known, missing) = match (is_known[top], is_known[top + width]) {
            (true, true) => continue,
            (true, false) => (top, top + width),
            (false, true) => (top + width, top),
            (false, false) => {
                for address in [top, top + width] {
                    picture.macroblocks[address] = Macroblock::new(None);
                }
                continue;
            }
        };
        if !picture.macroblocks[known].is_field {
            continue;
        }
        for plane in 0..3 {
            let (width, height) = picture.format.macroblock_size(plane);
            let (from, stride) = picture.lines_of(known, plane);
            let (to, _) = picture.lines_of(missing, plane);
            with_planes!(&mut picture.planes, planes => {
                for y in 0..height {
                    let from = from + y * stride;
                    planes[plane].copy_within(from..from + width, to + y * stride);
                }
            });
        }
        picture.macroblocks[missing] = Macroblock {
            slice: None,
            ..picture.macroblocks[known].clone()
        };
        is_known[missing] = true;
    }
}

/// The macroblocks on each side that have samples.
struct Around {
    left: Option<usize>,
    right: Option<usize>,
    above: Option<usize>,
    below: Option<usize>,
}

impl Around {
    fn new(picture: &Picture, is_known: &[bool], address: usize) -> Around {
        let width = picture.width_in_mbs;
        let x = address % width;
        let known = |other: usize| is_known.get(other).is_some_and(|k| *k).then_some(other);
        Around {
            left: (x > 0).then(|| address - 1).and_then(known),
            right: (x + 1 < width).then_some(address + 1).and_then(known),
            above: address.checked_sub(width).and_then(known),
            below: known(address + width),
        }
    }
}

/// Whether a picture that has only intra macroblocks shows something else
/// than the one before it.
fn is_new_scene(picture: &Picture, before: &View) -> bool {
    let mut difference = 0;
    let mut count = 0;
    for (address, mb) in picture.macroblocks.iter().enumerate() {
        if mb.slice.is_none() {
            continue;
        }
        if !mb.is_intra() {
            return false;
        }
        let (at, stride) = picture.origin(address, 0);
        with_planes!(&picture.planes, planes => {
            difference += difference_to(&planes[0], stride, at, before);
        });
        count += 256;
    }
    difference > (NEW_SCENE << (picture.format.luma_depth - 8)) * count
}

/// The sum of the differences between the luma samples of a macroblock, which
/// starts at index `at`, and those in another picture.
fn difference_to<S: Sample>(plane: &[S], stride: usize, at: usize, before: &View) -> u64 {
    let (x, y) = (at % stride, at / stride);
    let row = |row: usize| {
        let samples = &plane[at + row * stride..][..16];
        let pairs = samples.iter().zip(&before.samples::<S>(0, y + row)[x..]);
        pairs.map(|(a, b)| u64::from(distance(*a, *b))).sum::<u64>()
    };
    (0..16).map(row).sum()
}

fn distance<S: Sample>(a: S, b: S) -> u32 {
    let (a, b): (u32, u32) = (a.into(), b.into());
    a.abs_diff(b)
}

/// Predicts a macroblock from the reference and vector that fit best to the
/// samples around it.
fn copy(picture: &mut Picture, address: usize, around: &Around, references: &[Reference]) {
    let mut candidates = vec![(&references[0], MotionVector::default())];
    // The neighbours, each with its block at the middle of the shared edge.
    let neighbours = [
        (around.left, 7),
        (around.right, 4),
        (around.above, 13),
        (around.below, 1),
    ];
    for (neighbour, block) in neighbours {
        let Some(neighbour) = neighbour else { continue };
        let mb = &picture.macroblocks[neighbour];
        for list in 0..2 {
            let (index, vector) = mb.motion(list, block);
            let id = mb.ref_ids[list][block / 8 * 2 + block % 4 / 2];
            let reference = references.iter().find(|r| index >= 0 && r.id == id);
            if let Some(reference) = reference {
                let is_new = |(r, v): &(&Reference, _)| (r.id, *v) != (id, vector);
                if candidates.iter().all(is_new) {
                    candidates.push((reference, vector));
                }
            }
        }
    }

    let width = picture.width_in_mbs;
    let area = Area {
        x: address % width * 16,
        y: address / width * 16,
        width: 16,
        height: 16,
    };
    let stride = picture.stride(0);
    let lines = Lines { start: 0, stride };
    let mut predict = |(reference, vector): (&Reference, MotionVector)| {
        let sources = [Some((&reference.view, vector, 0)), None];
        let planes = &mut picture.planes;
        inter::predict(planes, picture.format, lines, area, sources, None);
        with_planes!(planes, planes => mismatch(&planes[0], stride, area, around))
    };
    let mut best = candidates[0];
    if candidates.len() > 1 {
        let costs = candidates.iter().map(|c| (predict(*c), *c));
        best = costs.min_by_key(|(cost, _)| *cost).map_or(best, |c| c.1);
    }
    predict(best);
    let (reference, vector) = best;
    let mut mb = Macroblock::new(None);
    mb.ref_idx[0] = [0; 4];
    mb.ref_ids[0] = [reference.id; 4];
    mb.vectors[0] = [vector; 16];
    picture.macroblocks[address] = mb;
    picture.use_reference(reference);
}

/// How much the luma samples along the edges of a macroblock differ from
/// those across.
fn mismatch<S: Sample>(plane: &[S], stride: usize, area: Area, around: &Around) -> u32 {
    let at = area.y * stride + area.x;
    let edge = |is_there: bool, inside: usize, across: isize, step: usize| -> u32 {
        if !is_there {
            return 0;
        }
        let pair = |i: usize| {
            let inside = inside + i * step;
            distance(plane[inside], plane[inside.wrapping_add_signed(across)])
        };
        (0..16).map(pair).sum()
    };
    let row = stride as isize;
    edge(around.left.is_some(), at, -1, stride)
        + edge(around.right.is_some(), at + 15, 1, stride)
        + edge(around.above.is_some(), at, -row, 1)
        + edge(around.below.is_some(), at + 15 * stride, row, 1)
}

/// Fills a macroblock with a mix of the samples next to its four sides, in
/// which the closer ones count more.
fn spread(picture: &mut Picture, address: usize, around: &Around) {
    for plane in 0..3 {
        let size = picture.format.macroblock_size(plane);
        let (at, stride) = picture.origin(address, plane);
        with_planes!(&mut picture.planes, planes => {
            spread_plane(&mut planes[plane], stride, at, size, around);
        });
    }
}

fn spread_plane<S: Sample>(
    samples: &mut [S],
    stride: usize,
    at: usize,
    (width, height): (usize, usize),
    around: &Around,
) {
    // What counts is the distance in the picture, where chroma samples can be
    // further apart in a row than in a column.
    let aspect = height / width;
    for y in 0..height {
        for x in 0..width {
            let here = at + y * stride + x;
            let sides = [
                around.left.map(|_| (here - x - 1, (width - x) * aspect)),
                around.right.map(|_| (here - x + width, (x + 1) * aspect)),
                around.above.map(|_| (at + x - stride, height - y)),
                around.below.map(|_| (at + x + height * stride, y + 1)),
            ];
            let (mut sum, mut weights) = (0u32, 0);
            for (other, weight) in sides.into_iter().flatten() {
                let weight = weight as u32;
                let sample: u32 = samples[other].into();
                sum += sample * weight;
                weights += weight;
            }
            // Without anything around it stays grey.
            if let Some(mean) = (sum + weights / 2).checked_div(weights) {
                samples[here] = S::truncate(mean as i32);
            }
        }
    }
}
