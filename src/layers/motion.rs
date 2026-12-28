//! Motion that macroblocks take from the layer below (clause G.8.6.1).

use super::geometry::{Area, Relation};
use super::picture::Layer;
use crate::inter::MotionVector;
use crate::picture::Macroblock;

/// What a macroblock can take from the layer below.
#[derive(Debug, Clone, Default)]
pub(crate) struct Motion {
    /// Whether that layer has intra macroblocks there. The rest is not used then.
    pub is_intra: bool,
    /// Like those of [`Macroblock`].
    pub ref_idx: [[i8; 4]; 2],
    pub vectors: [[MotionVector; 16]; 2],
}

impl Motion {
    /// The motion of a macroblock itself.
    pub fn of(macroblock: &Macroblock) -> Motion {
        Motion {
            is_intra: macroblock.is_intra(),
            ref_idx: macroblock.ref_idx,
            vectors: macroblock.vectors,
        }
    }

    /// Leaves out what P slices do not have.
    pub fn drop_list_1(&mut self) {
        self.ref_idx[1] = [-1; 4];
        self.vectors[1] = [MotionVector::default(); 16];
    }
}

/// What a slice says about the motion that its macroblocks take from below.
pub(crate) struct MotionRules<'a> {
    pub is_b: bool,
    /// `direct_8x8_inference_flag`
    pub direct_8x8_inference: bool,
    /// Finds the area that the lower layer covered in a reference picture, from
    /// its list and index. `None` if the area never changes.
    pub area_of: Option<&'a dyn Fn(usize, i8) -> Option<Area>>,
}

/// The motion of a 4x4 block, with both reference indices as -1 for intra.
#[derive(Clone, Copy)]
struct Block {
    ref_idx: [i8; 2],
    vectors: [[i32; 2]; 2],
}

/// Gives each of four parts that has nothing something of another one: of the one
/// beside it, else of the one above or below it, else of the opposite one.
fn fill<T: Copy>(parts: &mut [T; 4], has_none: impl Fn(&T) -> bool) {
    let before = *parts;
    for (i, part) in parts.iter_mut().enumerate() {
        if has_none(part) {
            let others = [i ^ 1, i ^ 2, i ^ 3].map(|other| before[other]);
            if let Some(other) = others.into_iter().find(|other| !has_none(other)) {
                *part = other;
            }
        }
    }
}

/// The four blocks in each 8x8 block.
fn blocks_of(part: usize) -> [usize; 4] {
    let first = part / 2 * 8 + part % 2 * 2;
    [first, first + 1, first + 4, first + 5]
}

impl Relation {
    /// The motion of the lower layer at the place of a macroblock.
    pub fn motion(
        &self,
        below: &Layer,
        address: usize,
        is_field: bool,
        rules: &MotionRules,
    ) -> Motion {
        let is_field = is_field || self.current.is_field;
        let mut blocks: [Option<Block>; 16] = std::array::from_fn(|i| {
            let (x, y) = (4 * (i % 4) as i32 + 1, 4 * (i / 4) as i32 + 1);
            let place = self.place(&below.picture, address, is_field, (x, y));
            let macroblock = &below.picture.macroblocks[place.address];
            (!macroblock.is_intra()).then(|| {
                let block = place.y / 4 * 4 + place.x / 4;
                self.block(macroblock, block, address, i, is_field, rules)
            })
        });
        if blocks.iter().all(|block| block.is_none()) {
            return Motion {
                is_intra: true,
                ref_idx: [[-1; 4]; 2],
                ..Motion::default()
            };
        }
        if !self.is_simple {
            let mut parts = [0, 1, 2, 3].map(|part| blocks_of(part).map(|i| blocks[i]));
            for part in &mut parts {
                fill(part, |block| block.is_none());
            }
            // Of a whole 8x8 block, the nearest blocks count.
            let before = parts;
            for (i, part) in parts
                .iter_mut()
                .enumerate()
                .filter(|(_, part)| part[0].is_none())
            {
                for across in 1..4 {
                    let other = &before[i ^ across];
                    if other[0].is_some() {
                        // Its side or corner that touches this one.
                        *part = std::array::from_fn(|at| other[at & !across | i & across]);
                        break;
                    }
                }
            }
            for (part, values) in parts.into_iter().enumerate() {
                for (i, value) in blocks_of(part).into_iter().zip(values) {
                    blocks[i] = value;
                }
            }
        }

        let nothing = Block {
            ref_idx: [-1; 2],
            vectors: [[0; 2]; 2],
        };
        let blocks = blocks.map(|block| block.unwrap_or(nothing));
        let mut motion = Motion::default();
        for part in 0..4 {
            let places = blocks_of(part);
            let mut vectors = [[[0; 2]; 4]; 2];
            for (list, vectors) in vectors.iter_mut().enumerate() {
                let indices = places.map(|i| blocks[i].ref_idx[list]);
                let mut found = places.map(|i| (blocks[i].ref_idx[list], blocks[i].vectors[list]));
                let mut index = indices[0];
                if !self.is_simple {
                    index = indices
                        .into_iter()
                        .fold(index, |a, b| match a >= 0 && b >= 0 {
                            true => a.min(b),
                            false => a.max(b),
                        });
                    fill(&mut found, |(other, _)| *other != index);
                    if rules.is_b && rules.direct_8x8_inference {
                        // The corner of the macroblock.
                        found = [found[part]; 4];
                    }
                }
                motion.ref_idx[list][part] = index;
                *vectors = found.map(|(_, vector)| vector);
            }
            if !self.is_simple {
                merge(&mut vectors[..1 + usize::from(rules.is_b)]);
            }
            for (list, vectors) in vectors.into_iter().enumerate() {
                for (i, [x, y]) in places.into_iter().zip(vectors) {
                    let limit = |v: i32| v.clamp(i16::MIN.into(), i16::MAX.into()) as i16;
                    motion.vectors[list][i] = MotionVector {
                        x: limit(x),
                        y: limit(y),
                    };
                }
            }
        }
        motion
    }

    /// The motion for block `target` of a macroblock, from a block of the lower
    /// layer.
    fn block(
        &self,
        macroblock: &Macroblock,
        block: usize,
        address: usize,
        target: usize,
        is_field: bool,
        rules: &MotionRules,
    ) -> Block {
        let fields = |is_field: bool| 1 + i32::from(is_field);
        let is_lower_field = macroblock.is_field || self.below.is_field;
        let mut out = Block {
            ref_idx: [-1; 2],
            vectors: [[0; 2]; 2],
        };
        for list in 0..2 {
            let index = i32::from(macroblock.ref_idx[list][block / 8 * 2 + block % 4 / 2]);
            if index < 0 {
                continue;
            }
            let index = index * (1 + i32::from(is_field) - i32::from(self.current.is_field))
                / (1 + i32::from(is_lower_field) - i32::from(self.below.is_field));
            let index = index.min(i8::MAX.into()) as i8;
            out.ref_idx[list] = index;

            let vector = macroblock.vectors[list][block];
            let vector = [
                i64::from(vector.x),
                i64::from(vector.y) * i64::from(fields(is_lower_field)),
            ];
            let size = [self.width, self.height * fields(self.current.is_field)];
            let below = [
                self.below.width,
                self.below.height * fields(self.below.is_field),
            ];
            let area = self.area;
            let other = rules.area_of.and_then(|area_of| area_of(list, index));
            let other = other.unwrap_or(area);
            for i in 0..2 {
                // How the area moved and grew since the reference picture.
                let moved = area.start[i] - other.start[i];
                let grew = area.end[i] - other.end[i] + moved;
                let (size, below) = (i64::from(size[i]), i64::from(below[i]));
                let scale = (((size + i64::from(grew)) << 16) + (below >> 1)) / below;
                let mut scaled = (vector[i] * scale + 32768) >> 16;
                if rules.area_of.is_some() {
                    let place = self.frame_place(address, is_field, target)[i] - area.start[i];
                    let scale = (((4 * i64::from(grew)) << 16) + (size >> 1)) / size;
                    scaled += ((i64::from(place) * scale + 32768) >> 16) - 4 * i64::from(moved);
                }
                let scaled = scaled.clamp(i32::MIN.into(), i32::MAX.into()) as i32;
                out.vectors[list][i] = match i {
                    0 => scaled,
                    _ => scaled / fields(is_field),
                };
            }
        }
        out
    }

    /// The place of a 4x4 block in the frame.
    fn frame_place(&self, address: usize, is_field: bool, block: usize) -> [i32; 2] {
        let (x, y, step) = self.corner(address, is_field);
        let (block_x, block_y) = (4 * (block % 4) as i32 + 1, 4 * (block / 4) as i32 + 1);
        let y = (y + block_y * step) * (1 + i32::from(self.current.is_field));
        [x + block_x, y]
    }
}

/// Makes the vectors of an 8x8 block the same, or those of each half, if they
/// almost are.
fn merge(lists: &mut [[[i32; 2]; 4]]) {
    let is_close = |a: usize, b: usize| {
        let mut all = lists.iter();
        all.all(|v| v[a][0].abs_diff(v[b][0]) + v[a][1].abs_diff(v[b][1]) <= 1)
    };
    let groups: &[&[usize]] = if is_close(0, 1) && is_close(0, 2) && is_close(0, 3) {
        &[&[0, 1, 2, 3]]
    } else if is_close(0, 1) && is_close(2, 3) {
        &[&[0, 1], &[2, 3]]
    } else if is_close(0, 2) && is_close(1, 3) {
        &[&[0, 2], &[1, 3]]
    } else {
        &[]
    };
    for vectors in lists {
        for group in groups {
            let count = group.len() as i32;
            let average = [0, 1].map(|i| {
                let sum: i32 = group.iter().map(|&place| vectors[place][i]).sum();
                (sum + count / 2) >> count.ilog2()
            });
            for &place in *group {
                vectors[place] = average;
            }
        }
    }
}
