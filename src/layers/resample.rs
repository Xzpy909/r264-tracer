//! Makes the samples and the residual of a smaller layer larger (clause G.8.6.2
//! and G.8.6.3).

use super::geometry::Relation;
use super::macroblock::Transform;
use super::picture::{Layer, samples};
use crate::picture::Picture;

/// Luma filters for each sixteenth between two samples.
const FILTERS: [[i32; 4]; 16] = [
    [0, 32, 0, 0],
    [-1, 32, 2, -1],
    [-2, 31, 4, -1],
    [-3, 30, 6, -1],
    [-3, 28, 8, -1],
    [-4, 26, 11, -1],
    [-4, 24, 14, -2],
    [-3, 22, 16, -3],
    [-3, 19, 19, -3],
    [-3, 16, 22, -3],
    [-2, 14, 24, -4],
    [-1, 11, 26, -4],
    [-1, 8, 28, -3],
    [-1, 6, 30, -3],
    [-1, 4, 31, -2],
    [-1, 2, 32, -1],
];

/// The most lines that are predicted at once: those of a macroblock and two on
/// each side.
const MAX_LINES: usize = 20;

/// Predicted samples of a macroblock, 16 in each row.
pub(crate) type Block = [i32; 256];

/// Where the samples of one direction are in the lower layer.
#[derive(Debug, Clone, Copy)]
struct Axis {
    offset: i64,
    scale: i64,
    add: i64,
    shift: u32,
    delta: i64,
}

impl Axis {
    /// The place in the lower layer, in sixteenths of a sample.
    fn at(&self, place: i32) -> i32 {
        let place = (i64::from(place) - self.offset) * self.scale + self.add;
        ((place >> (self.shift - 4)) - self.delta) as i32
    }
}

/// A macroblock whose samples are predicted, in one of its planes.
struct Target<'a> {
    relation: &'a Relation,
    plane: usize,
    /// Width and height of the macroblock in this plane.
    size: usize,
    /// Place of its first sample in the plane, and in the field if the lines of
    /// the two fields are predicted from separate ones.
    x: i32,
    y: i32,
    /// Whether it belongs to a field, and to the bottom field.
    is_field: bool,
    is_bottom: bool,
}

/// Which lines of a macroblock are predicted from the lower layer directly.
#[derive(Debug, Clone, Copy)]
struct Lines {
    /// Which field of the lower layer they come from, if it has any.
    is_bottom: bool,
    /// Whether these are only the lines of one field.
    is_half: bool,
    /// How many more are needed above and below.
    border: usize,
}

impl Lines {
    fn count(&self, size: usize) -> usize {
        (size >> usize::from(self.is_half)) + 2 * self.border
    }

    /// The place of a line within the macroblock.
    fn line(&self, y: usize) -> i32 {
        let line = y as i32 - self.border as i32;
        match self.is_half {
            true => 2 * line + i32::from(self.is_bottom),
            false => line,
        }
    }
}

impl Target<'_> {
    fn new(relation: &Relation, plane: usize, address: usize, is_field: bool) -> Target<'_> {
        let current = &relation.current;
        let is_field = is_field || current.is_field;
        let (x, y, _) = relation.corner(address, is_field);
        let chroma = i32::from(plane > 0);
        let row = address / (current.width as usize / 16);
        Target {
            relation,
            plane,
            size: 16 >> chroma,
            x: x >> chroma,
            y: y >> (chroma + i32::from(is_field) - i32::from(current.is_field)),
            is_field,
            is_bottom: is_field
                && if current.is_field {
                    current.is_bottom
                } else {
                    row % 2 == 1
                },
        }
    }

    /// See clause G.6.3.
    fn axes(&self, is_bottom: bool) -> [Axis; 2] {
        let Relation {
            current,
            below,
            inter_layer,
            ..
        } = self.relation;
        let chroma = i32::from(self.plane > 0);
        let frames = |height: i32, is_field: bool| height << i32::from(is_field);
        let below_height = frames(below.height, below.is_field);
        let mut height = frames(self.relation.height, current.is_field);
        let is_progressive = current.is_progressive && below.is_progressive;
        if !current.is_progressive && below.is_progressive {
            height /= 2;
        }
        let phase =
            |phases: [u8; 2]| phases.map(|p| if chroma == 1 { i64::from(p) - 1 } else { 0 });
        let mut phases = phase(self.relation.chroma_phase);
        let mut below_phases = phase(inter_layer.chroma_phase);
        let field = 4 * i64::from(is_bottom);
        if !is_progressive && below.is_progressive {
            phases[1] += field + 3 - i64::from(1 + chroma);
            below_phases[1] = 2 * below_phases[1] + 2;
        } else if !is_progressive {
            phases[1] += field;
            below_phases[1] += field;
        }
        let axis = |i: usize, size: i32, below: i32, start: i32, halving: u32| {
            let (size, below) = (size >> chroma, below >> chroma);
            let shift = self.relation.shift(below);
            let half = i64::from(size >> 1);
            let (size, below) = (i64::from(size), i64::from(below));
            let phase = ((below * (2 + phases[i])) << (shift - 2 - halving)) + half;
            Axis {
                offset: i64::from(start >> (chroma as u32 + halving)),
                scale: ((below << shift) + half) / size,
                add: phase / size + (1 << (shift - 5)),
                shift,
                delta: (4 >> halving) * (2 + below_phases[i]),
            }
        };
        let halving = u32::from(!is_progressive);
        [
            axis(0, self.relation.width, below.width, self.relation.left, 0),
            axis(1, height, below_height, self.relation.top, halving),
        ]
    }

    /// The coordinate of a line that [`Target::axes`] is for.
    fn line(&self, y: i32) -> i32 {
        let Relation { current, below, .. } = self.relation;
        let y = self.y + y;
        match current.is_progressive && below.is_progressive {
            true => y,
            false => y >> i32::from(!self.is_field),
        }
    }

    /// Predicts all lines, given a function that predicts some of them directly
    /// and one that finds the value between four others. `border` is how many
    /// lines the latter needs on each side.
    fn predict(
        &self,
        border: usize,
        predict: impl Fn(Lines, &mut [i32]),
        between: impl Fn([i32; 4]) -> i32,
    ) -> Block {
        let Relation { current, below, .. } = self.relation;
        let mut out = [0; 256];
        let direct = Lines {
            is_bottom: false,
            is_half: false,
            border: 0,
        };
        let mut lines = [0; 16 * MAX_LINES];
        if below.is_progressive && self.is_bottom {
            // The lines of the bottom field are between those of the top field.
            predict(Lines { border, ..direct }, &mut lines);
            for y in 0..self.size {
                for x in 0..self.size {
                    let at = |by: usize| lines[(y + border + by - 1) * 16 + x];
                    let ends = if border > 1 { [at(0), at(3)] } else { [0; 2] };
                    out[16 * y + x] = between([ends[0], at(1), at(2), ends[1]]);
                }
            }
        } else if self.is_field || (current.is_progressive && below.is_progressive) {
            let is_bottom = self.is_bottom && !below.is_progressive;
            predict(
                Lines {
                    is_bottom,
                    ..direct
                },
                &mut out,
            );
        } else if below.is_progressive || below.is_field || current.is_progressive {
            // A frame from a single field. The other lines are between.
            let is_bottom = below.is_field && below.is_bottom;
            let field = Lines {
                is_bottom,
                is_half: true,
                border,
            };
            predict(field, &mut lines);
            let bottom = usize::from(is_bottom);
            for y in 0..self.size {
                for x in 0..self.size {
                    let middle = y / 2 + border;
                    out[16 * y + x] = if y % 2 == bottom {
                        lines[middle * 16 + x]
                    } else {
                        let at = |by: usize| lines[(middle + by - bottom - 1) * 16 + x];
                        let ends = if border > 1 { [at(0), at(3)] } else { [0; 2] };
                        between([ends[0], at(1), at(2), ends[1]])
                    };
                }
            }
        } else {
            for is_bottom in [false, true] {
                let field = Lines {
                    is_bottom,
                    is_half: true,
                    border: 0,
                };
                predict(field, &mut lines);
                for y in 0..self.size / 2 {
                    let to = &mut out[16 * (2 * y + usize::from(is_bottom))..][..self.size];
                    to.copy_from_slice(&lines[16 * y..][..self.size]);
                }
            }
        }
        out
    }
}

/// The lines of a picture or of one of its fields.
#[derive(Clone, Copy)]
struct Field {
    /// Distance between its lines in lines of the picture, and the first one.
    step: i32,
    first: i32,
    /// Number of lines.
    height: i32,
}

impl Field {
    fn new(relation: &Relation, plane: usize, is_bottom: bool) -> Field {
        let below = &relation.below;
        let has_fields = !below.is_progressive && !below.is_field;
        let step = 1 + i32::from(has_fields);
        Field {
            step,
            first: i32::from(has_fields && is_bottom),
            height: (below.height >> i32::from(plane > 0)) / step,
        }
    }

    /// The nearest line of the picture.
    fn line(&self, y: i32) -> usize {
        (self.step * y.clamp(0, self.height - 1) + self.first) as usize
    }
}

/// The macroblock at a sample of a plane, and the line of the sample in it.
fn macroblock_at(picture: &Picture, size: usize, x: usize, y: usize) -> (usize, usize) {
    let (column, row) = (x / size, y / size);
    let width = picture.width_in_mbs;
    if picture.has_pairs {
        let first = row / 2 * 2;
        if picture.macroblocks[first * width + column].is_field {
            return ((first + y % 2) * width + column, y % (2 * size) / 2);
        }
    }
    (row * width + column, y % size)
}

fn weigh(weights: [i32; 4], values: [i32; 4]) -> i32 {
    weights[0] * values[0]
        + weights[1] * values[1]
        + weights[2] * values[2]
        + weights[3] * values[3]
}

/// Samples of the lower layer around a macroblock, with those that are not
/// available replaced.
struct Around {
    width: usize,
    height: usize,
    x: i32,
    y: i32,
    samples: Vec<u8>,
}

impl Relation {
    /// Predicts the samples of a macroblock from the intra macroblocks of the
    /// lower layer.
    pub fn intra(&self, below: &Layer, plane: usize, address: usize, is_field: bool) -> Block {
        let target = Target::new(self, plane, address, is_field);
        let is_luma = plane == 0;
        let predict = |lines: Lines, out: &mut [i32]| {
            let [across, down] = target.axes(lines.is_bottom);
            let axes = [across, down];
            let around = target
                .nearest_samples(below, axes, lines)
                .unwrap_or_else(|| target.samples_around(below, axes, lines.is_bottom));
            let columns: [(usize, usize); 16] = std::array::from_fn(|x| {
                let at = across.at(target.x + x.min(target.size - 1) as i32) - 16 * around.x;
                ((at >> 4) as usize, (at & 15) as usize)
            });
            let mut row = vec![0; around.width];
            for y in 0..lines.count(target.size) {
                let at = down.at(target.line(lines.line(y))) - 16 * around.y;
                let (first, phase) = ((at >> 4) as usize, (at & 15) as usize);
                let line = |y: usize| &around.samples[y * around.width..][..around.width];
                let out = &mut out[16 * y..][..target.size];
                if is_luma {
                    let filter = FILTERS[phase];
                    let upper = line(first - 1).iter().zip(line(first));
                    let lower = line(first + 1).iter().zip(line(first + 2));
                    for (value, ((&a, &b), (&c, &d))) in row.iter_mut().zip(upper.zip(lower)) {
                        let samples = [a, b, c, d].map(i32::from);
                        *value = weigh(filter, samples);
                    }
                    for (value, (x, phase)) in out.iter_mut().zip(columns) {
                        let samples = [row[x - 1], row[x], row[x + 1], row[x + 2]];
                        *value = ((weigh(FILTERS[phase], samples) + 512) >> 10).clamp(0, 255);
                    }
                } else {
                    let phase = phase as i32;
                    let lines = line(first).iter().zip(line(first + 1));
                    for (value, (&a, &b)) in row.iter_mut().zip(lines) {
                        *value = (16 - phase) * i32::from(a) + phase * i32::from(b);
                    }
                    for (value, (x, phase)) in out.iter_mut().zip(columns) {
                        let phase = phase as i32;
                        *value = ((16 - phase) * row[x] + phase * row[x + 1] + 128) >> 8;
                    }
                }
            }
        };
        match is_luma {
            true => target.predict(2, predict, |[a, b, c, d]| {
                ((19 * (b + c) - 3 * (a + d) + 16) >> 5).clamp(0, 255)
            }),
            false => target.predict(1, predict, |[_, b, c, _]| (b + c + 1) >> 1),
        }
    }

    /// Predicts the residual of a macroblock.
    pub fn residual(&self, below: &Layer, plane: usize, address: usize, is_field: bool) -> Block {
        let target = Target::new(self, plane, address, is_field);
        let size = target.size;
        let stride = below.picture.stride(plane);
        let predict = |lines: Lines, out: &mut [i32]| {
            let [across, down] = target.axes(lines.is_bottom);
            let field = Field::new(self, plane, lines.is_bottom);
            let last = below.picture.width_in_mbs * size - 1;
            // Which transform block a sample belongs to.
            let block = |x: usize, y: usize| {
                let (address, y) = macroblock_at(&below.picture, size, x, y);
                let is_large = plane == 0 && below.states[address].transform == Transform::Eight;
                let side = if is_large { 8 } else { 4 };
                (address, y / side, x % size / side)
            };
            let columns: [([usize; 2], i32); 16] = std::array::from_fn(|x| {
                let at = across.at(target.x + x.min(size - 1) as i32);
                let place = |x: i32| x.clamp(0, last as i32) as usize;
                ([place(at >> 4), place((at >> 4) + 1)], at & 15)
            });
            for y in 0..lines.count(size) {
                let at = down.at(target.line(lines.line(y)));
                let phase = at & 15;
                let rows = [field.line(at >> 4), field.line((at >> 4) + 1)];
                let row = rows.map(|y| &below.residual[plane][y * stride..][..stride]);
                for (value, (columns, across)) in out[16 * y..][..size].iter_mut().zip(columns) {
                    let halves = [0, 1].map(|i| {
                        let [a, b] = columns.map(|x| i32::from(row[i][x]));
                        if a == b {
                            return 16 * a;
                        }
                        match block(columns[0], rows[i]) == block(columns[1], rows[i]) {
                            true => (16 - across) * a + across * b,
                            false if across < 8 => 16 * a,
                            false => 16 * b,
                        }
                    });
                    let nearest = columns[(across / 8) as usize];
                    *value = if halves[0] == halves[1] {
                        (halves[0] + 8) >> 4
                    } else if block(nearest, rows[0]) == block(nearest, rows[1]) {
                        ((16 - phase) * halves[0] + phase * halves[1] + 128) >> 8
                    } else {
                        (halves[usize::from(phase >= 8)] + 8) >> 4
                    };
                }
            }
        };
        target.predict(1, predict, |[_, b, c, _]| (b + c + 1) >> 1)
    }
}

impl Target<'_> {
    /// Only those samples that are needed for some lines, if all of them are
    /// available.
    fn nearest_samples(&self, below: &Layer, axes: [Axis; 2], lines: Lines) -> Option<Around> {
        if self.relation.inter_layer.constrained_intra_resampling_flag {
            return None;
        }
        // One before the first place and two after the last one.
        let range = |first: i32, last: i32| (first >> 4) - 1..(last >> 4) + 3;
        let size = self.size as i32;
        let across = range(axes[0].at(self.x), axes[0].at(self.x + size - 1));
        let line = |y: usize| axes[1].at(self.line(lines.line(y)));
        let down = range(line(0), line(lines.count(self.size) - 1));

        let field = Field::new(self.relation, self.plane, lines.is_bottom);
        let picture = &below.picture;
        let (plane, stride) = (&samples(picture)[self.plane], picture.stride(self.plane));
        let last = stride as i32 - 1;
        // In damaged streams the lower layer can end before the macroblock.
        if across.start > last || across.end <= 0 {
            return None;
        }
        let (left, right) = (across.start.clamp(0, last), (across.end - 1).clamp(0, last));
        let (left, right) = (left as usize, right as usize);
        let is_known = |x: usize, y: usize| {
            let (address, _) = macroblock_at(picture, self.size, x, y);
            picture.macroblocks[address].is_intra()
        };
        let mut samples = Vec::with_capacity(across.len() * down.len());
        let mut known_row = usize::MAX;
        for y in down.clone() {
            let y = field.line(y);
            // The lines of a field can take turns with those of the other one.
            let row = y / self.size;
            if picture.has_pairs || row != known_row {
                let mut columns = (left..right).step_by(self.size).chain([right]);
                if !columns.all(|x| is_known(x, y)) {
                    return None;
                }
                known_row = row;
            }
            let line = &plane[y * stride..][..stride];
            let before = (left as i32 - across.start) as usize;
            samples.resize(samples.len() + before, line[left]);
            samples.extend_from_slice(&line[left..=right]);
            samples.resize(
                samples.len() + across.len() - before - (right + 1 - left),
                line[right],
            );
        }
        Some(Around {
            width: across.len(),
            height: down.len(),
            x: across.start,
            y: down.start,
            samples,
        })
    }

    /// See clause G.8.6.2.2.
    fn samples_around(&self, below: &Layer, axes: [Axis; 2], is_bottom: bool) -> Around {
        let size = self.size as i32;
        let half = size / 2;
        let ends = [
            [axes[0].at(self.x), axes[0].at(self.x + size - 1)],
            [axes[1].at(self.line(0)), axes[1].at(self.line(size - 1))],
        ];
        // The specification also takes steps of 16 samples for chroma, with which
        // some that are needed would not be replaced.
        let first = |place: i32| (place >> 4).div_euclid(size) * size;
        let [start_x, start_y] = ends.map(|[min, _]| first(min - 64) - half);
        let [end_x, end_y] = ends.map(|[_, max]| first(max + 79) + 3 * half);
        let (width, height) = ((end_x - start_x) as usize, (end_y - start_y) as usize);

        let field = Field::new(self.relation, self.plane, is_bottom);
        let picture = &below.picture;
        let (plane, stride) = (&samples(picture)[self.plane], picture.stride(self.plane));
        let last = (picture.width_in_mbs * self.size) as i32 - 1;
        let columns: Vec<usize> = (0..width as i32)
            .map(|x| (x + start_x).clamp(0, last) as usize)
            .collect();
        let rows: Vec<usize> = (0..height as i32)
            .map(|y| field.line(y + start_y))
            .collect();
        // The slice of an intra macroblock at a sample, or `None` for others.
        let slice_at = |x: usize, y: usize| {
            let (address, _) = macroblock_at(picture, self.size, x, y);
            let macroblock = &picture.macroblocks[address];
            macroblock.is_intra().then(|| below.states[address].slice)
        };
        let only_slice = if self.relation.inter_layer.constrained_intra_resampling_flag {
            // That of the first intra macroblock.
            let between = |[min, max]: [i32; 2], start: i32| {
                ((min >> 4) - start + 1) as usize..(((max + 15) >> 4) - start).max(0) as usize
            };
            let across = between(ends[0], start_x);
            let mut places =
                between(ends[1], start_y).flat_map(|y| across.clone().map(move |x| (x, y)));
            Some(places.find_map(|(x, y)| slice_at(columns[x], rows[y])))
        } else {
            None
        };

        let mut samples = vec![0; width * height];
        let mut is_available = vec![false; width * height];
        let mut is_complete = true;
        for (y, &from) in rows.iter().enumerate() {
            let from_row = &plane[from * stride..][..stride];
            let mut known = (usize::MAX, false);
            for (x, &column) in columns.iter().enumerate() {
                if column / self.size != known.0 {
                    let slice = slice_at(column, from);
                    let is_usable = slice.is_some() && only_slice.is_none_or(|only| only == slice);
                    known = (column / self.size, is_usable);
                }
                if known.1 {
                    samples[y * width + x] = from_row[column];
                    is_available[y * width + x] = true;
                } else {
                    is_complete = false;
                }
            }
        }
        let mut around = Around {
            width,
            height,
            x: start_x,
            y: start_y,
            samples,
        };
        if !is_complete {
            around.fill(&is_available, self.size as i32);
        }
        around
    }
}

impl Around {
    /// Replaces samples that are not available (clause G.8.6.2.2.2), given the
    /// size of a macroblock.
    fn fill(&mut self, is_available: &[bool], size: i32) {
        let half = size / 2;
        let width = self.width as i32;
        let index = |x: i32, y: i32| (y * width + x) as usize;
        let has = |x: i32, y: i32| is_available[index(x, y)];
        // How far it is to the nearest macroblock on the other side of an edge.
        let distance = |at: i32| match at.rem_euclid(size) {
            place if place >= half => place - size,
            place => place + 1,
        };
        for y in half..self.height as i32 - half {
            let mut to_y = distance(y + self.y);
            let first_to_y = to_y;
            let other_to_y = to_y - (half + 1) * to_y.signum();
            for x in half..width - half {
                if has(x, y) {
                    continue;
                }
                let to_x = distance(x + self.x);
                to_y = first_to_y;
                let beside = has(x - to_x, y);
                let [above, corner] = [x, x - to_x].map(|x| has(x, y - to_y));
                let [other_above, other_corner] = [x, x - to_x].map(|x| has(x, y - other_to_y));
                let is_nearer = other_to_y.abs() < to_y.abs();
                if (!above && other_above && beside)
                    || (!beside && !above && !corner && (other_above || other_corner))
                    || (is_nearer
                        && ((above && other_above)
                            || ((above || corner) && (other_above || other_corner) && !beside)))
                {
                    to_y = other_to_y;
                }
                let above = has(x, y - to_y);
                let corner = has(x - to_x, y - to_y);
                let p = |x: i32, y: i32| i32::from(self.samples[index(x, y)]);
                let value = if beside && above {
                    self.diagonal((x, y), (to_x, to_y), corner)
                } else if beside {
                    p(x - to_x, y)
                } else if above {
                    p(x, y - to_y)
                } else if corner {
                    p(x - to_x, y - to_y)
                } else {
                    continue;
                };
                self.samples[index(x, y)] = value as u8;
            }
        }
    }

    /// The value for a sample that has others beside it and above or below it.
    fn diagonal(&self, (x, y): (i32, i32), (to_x, to_y): (i32, i32), has_corner: bool) -> i32 {
        let corner_place = (x - to_x, y - to_y);
        let (next_x, next_y) = (
            corner_place.0 + to_x.signum(),
            corner_place.1 + to_y.signum(),
        );
        let plain = |x: i32, y: i32| i32::from(self.samples[y as usize * self.width + x as usize]);
        let corner = match has_corner {
            true => plain(corner_place.0, corner_place.1),
            false => (plain(corner_place.0, next_y) + plain(next_x, corner_place.1) + 1) >> 1,
        };
        let p = |x: i32, y: i32| {
            if (x, y) == corner_place {
                corner
            } else {
                plain(x, y)
            }
        };
        let sign = (to_x * to_y).signum();
        let three = match to_x.abs() - to_y.abs() {
            1.. => {
                let (x, y) = (x - sign * to_y, corner_place.1);
                [p(x - 1, y), p(x, y), p(x + 1, y)]
            }
            0 => [p(next_x, corner_place.1), corner, p(corner_place.0, next_y)],
            _ => {
                let (x, y) = (corner_place.0, y - sign * to_x);
                [p(x, y - 1), p(x, y), p(x, y + 1)]
            }
        };
        (three[0] + 2 * three[1] + three[2] + 2) >> 2
    }
}
