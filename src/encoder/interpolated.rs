//! Samples of pictures that others are predicted from, with margins around them. Luma has
//! the samples at half positions as well (clause 8.4.2.2.1). So the motion search finds all
//! of them ready, or takes the average of two.
//!
//! The planes can come in parts, so that other threads can read from the first ones while the
//! picture is still being encoded. Reading from a later one waits until it is there.

use std::sync::Arc;

use super::cost::Block;
use crate::inter::{Area, MotionVector};
use crate::parts::Parts;
use crate::sample::Sample;

/// How many lines each part of luma has of its own, as a power of two. Threads that follow
/// each other through a picture stay about that far apart.
const PART_SHIFT: u32 = 6;

/// How many lines of the next part each one has as well, so that any block of luma with the
/// samples next to it lies within a single part.
const OVERLAP: usize = 18;

/// For planes in a single part. No plane has so many lines.
const WHOLE_SHIFT: u32 = 31;

/// The planes of luma, by the places of their samples.
const WHOLE: usize = 0;
const RIGHT: usize = 1;
const BELOW: usize = 2;
const CENTRE: usize = 3;

/// For each position in quarters of a sample, in rows of four: the two planes with the
/// nearest samples, and whether these are one further to the right or below. They are the
/// same where no average is needed.
const NEAREST: [[(usize, usize, usize); 2]; 16] = [
    [(WHOLE, 0, 0), (WHOLE, 0, 0)],
    [(WHOLE, 0, 0), (RIGHT, 0, 0)],
    [(RIGHT, 0, 0), (RIGHT, 0, 0)],
    [(WHOLE, 1, 0), (RIGHT, 0, 0)],
    [(WHOLE, 0, 0), (BELOW, 0, 0)],
    [(RIGHT, 0, 0), (BELOW, 0, 0)],
    [(RIGHT, 0, 0), (CENTRE, 0, 0)],
    [(RIGHT, 0, 0), (BELOW, 1, 0)],
    [(BELOW, 0, 0), (BELOW, 0, 0)],
    [(BELOW, 0, 0), (CENTRE, 0, 0)],
    [(CENTRE, 0, 0), (CENTRE, 0, 0)],
    [(CENTRE, 0, 0), (BELOW, 1, 0)],
    [(WHOLE, 0, 1), (BELOW, 0, 0)],
    [(BELOW, 0, 0), (RIGHT, 0, 1)],
    [(CENTRE, 0, 0), (RIGHT, 0, 1)],
    [(BELOW, 1, 0), (RIGHT, 0, 1)],
];

/// One or more planes of the same size with margins around them.
pub(super) struct Expanded<const N: usize> {
    /// Those of the picture, without the margins.
    width: usize,
    height: usize,
    stride: usize,
    /// Each part starts two to this power lines after the one before.
    shift: u32,
    parts: Parts<[Vec<u8>; N]>,
}

/// Cb or Cr of a picture.
pub(super) type Chroma = Expanded<1>;

/// Luma of a picture: the samples themselves, those half a sample to the right of them, those
/// half a sample below, and those with both.
pub(super) type Interpolated = Expanded<4>;

/// The part of some planes that does not have all of its lines yet.
struct Growing<const N: usize> {
    number: usize,
    planes: [Vec<u8>; N],
    /// How many lines of the picture there are so far.
    lines: usize,
    /// Space for the filter.
    sums: Vec<i16>,
}

impl<const N: usize> Growing<N> {
    fn new() -> Growing<N> {
        Growing {
            number: 0,
            planes: [const { Vec::new() }; N],
            lines: 0,
            sums: Vec::new(),
        }
    }
}

impl<const N: usize> Expanded<N> {
    /// How many samples there are around a plane on each side. They are the same as those at
    /// its edge.
    const MARGIN: usize = if N == 1 { 16 } else { 32 };

    /// How far before the first row or column of a plane a block can start, and how far after
    /// the last one. All blocks that are further out look the same as there.
    const OUTSIDE: [i32; 2] = [Self::MARGIN as i32 / 4 * 3, Self::MARGIN as i32 / 4];

    /// See [`OVERLAP`].
    const OVERLAP: usize = if N == 1 { OVERLAP / 2 } else { OVERLAP };

    /// How many lines after the current one the filter for half positions needs.
    const AFTER: usize = if N == 1 { 0 } else { 3 };

    /// `samples` are those of a picture without any padding.
    pub fn new(samples: &[u8], width: usize, height: usize) -> Expanded<N> {
        let planes = Expanded::empty(width, height, WHOLE_SHIFT);
        planes.add(&mut Growing::new(), samples);
        planes
    }

    /// Planes without any samples so far.
    fn empty(width: usize, height: usize, shift: u32) -> Expanded<N> {
        let last = height + Self::MARGIN + Self::OUTSIDE[1] as usize;
        Expanded {
            width,
            height,
            stride: width + 2 * Self::MARGIN,
            shift,
            parts: Parts::new((last >> shift) + 1),
        }
    }

    /// The same for planes that come in parts.
    fn in_parts(width: usize, height: usize) -> Expanded<N> {
        let shift = if N == 1 { PART_SHIFT - 1 } else { PART_SHIFT };
        Expanded::empty(width, height, shift)
    }

    /// Adds the next rows of the picture, and publishes the parts that are complete then.
    fn add(&self, growing: &mut Growing<N>, samples: &[u8]) {
        for row in samples.chunks_exact(self.width) {
            let is_first = growing.lines == 0;
            if is_first {
                self.make_room(growing);
            }
            growing.lines += 1;
            let is_last = growing.lines == self.height;
            let margins = usize::from(is_first) + usize::from(is_last);
            for _ in 0..1 + margins * Self::MARGIN {
                self.push(growing, row);
            }
            if is_last {
                self.finish(growing);
            }
        }
    }

    /// Adds a line with its margins.
    fn push(&self, growing: &mut Growing<N>, row: &[u8]) {
        let stride = self.stride;
        let whole = &mut growing.planes[WHOLE];
        whole.resize(whole.len() + Self::MARGIN, row[0]);
        whole.extend_from_slice(row);
        whole.resize(whole.len() + Self::MARGIN, row[row.len() - 1]);
        let lines = whole.len() / stride;
        if let [whole, right, below, centre] = &mut growing.planes[..] {
            // No block gets so far out that the first two lines would matter.
            let line = right.len() / stride;
            if line + Self::AFTER >= lines {
                return;
            }
            for plane in [&mut *right, &mut *below, &mut *centre] {
                plane.resize((line + 1) * stride, 0);
            }
            if line >= 2 {
                let row = |y: usize| &whole[y * stride..][..stride];
                let out = line * stride..;
                let sums = &mut growing.sums;
                sums.resize(stride, 0);
                filter_row(row(line), &mut right[out.clone()]);
                let rows = [-2, -1, 0, 1, 2, 3].map(|y| row(line.wrapping_add_signed(y)));
                filter_column(rows, sums, &mut below[out.clone()]);
                filter_sums(sums, &mut centre[out]);
            }
        }
        // The last part has to wait for the last line.
        let is_complete = lines == (1 << self.shift) + Self::OVERLAP + Self::AFTER;
        if is_complete && growing.number + 1 < self.parts.len() {
            self.publish(growing);
        }
    }

    /// Makes room for all lines of a part.
    fn make_room(&self, growing: &mut Growing<N>) {
        let all = self.height + 2 * Self::MARGIN;
        let left = all - (growing.number << self.shift);
        let lines = left.min((1 << self.shift) + Self::OVERLAP + Self::AFTER);
        for plane in &mut growing.planes {
            plane.reserve_exact(lines * self.stride);
        }
    }

    /// Lets others read from a part, and starts with the next one.
    fn publish(&self, growing: &mut Growing<N>) {
        let planes = std::mem::replace(&mut growing.planes, [const { Vec::new() }; N]);
        let number = growing.number;
        growing.number += 1;
        if growing.number < self.parts.len() {
            self.make_room(growing);
            for (plane, next) in planes.iter().zip(&mut growing.planes) {
                next.extend_from_slice(&plane[self.stride << self.shift..]);
            }
        }
        self.parts.set(number, planes);
    }

    /// Publishes what is left after the last line.
    fn finish(&self, growing: &mut Growing<N>) {
        while growing.number < self.parts.len() {
            // No block starts that far down either.
            let size = growing.planes[WHOLE].len();
            for plane in &mut growing.planes {
                plane.resize(size, 0);
            }
            self.publish(growing);
        }
    }

    /// Publishes parts without an image in place of all that are left.
    fn give_up(&self, growing: &mut Growing<N>) {
        for number in growing.number..self.parts.len() {
            let lines = (self.height + 2 * Self::MARGIN) - (number << self.shift);
            let lines = lines.min((1 << self.shift) + Self::OVERLAP);
            let planes = [(); N].map(|()| vec![128; lines * self.stride]);
            self.parts.set(number, planes);
        }
        growing.number = self.parts.len();
    }

    /// The part with a sample and the index that it has there. If that is far outside, it is
    /// one that is the start of a block that looks the same.
    #[inline]
    fn place(&self, x: i32, y: i32) -> (&[Vec<u8>; N], usize) {
        let limit = |at: i32, size: usize| {
            let at = at.clamp(-Self::OUTSIDE[0], size as i32 + Self::OUTSIDE[1]);
            (at + Self::MARGIN as i32) as usize
        };
        let line = limit(y, self.height);
        let part = self.parts.get(line >> self.shift);
        let line = line & ((1 << self.shift) - 1);
        (part, line * self.stride + limit(x, self.width))
    }

    /// The rows of the picture itself.
    pub fn rows(&self) -> impl Iterator<Item = &[u8]> {
        (0..self.height).map(|y| {
            let (part, at) = self.place(0, y as i32);
            &part[WHOLE][at..][..self.width]
        })
    }
}

/// A picture that others can be predicted from.
pub(super) struct Margins {
    pub luma: Interpolated,
    pub chroma: [Chroma; 2],
}

impl Margins {
    /// One without any samples so far. `width` and `height` are those of luma.
    pub fn in_parts(width: usize, height: usize) -> Margins {
        Margins {
            luma: Expanded::in_parts(width, height),
            chroma: [(); 2].map(|()| Expanded::in_parts(width / 2, height / 2)),
        }
    }
}

/// Completes [`Margins`] from top to bottom. If this goes away early, the rest gets grey, so
/// that no thread waits for it forever.
pub(super) struct Filler {
    margins: Arc<Margins>,
    luma: Growing<4>,
    chroma: [Growing<1>; 2],
}

impl Filler {
    pub fn new(margins: Arc<Margins>) -> Filler {
        Filler {
            margins,
            luma: Growing::new(),
            chroma: [(); 2].map(|()| Growing::new()),
        }
    }

    /// Adds the next rows of each plane. They do not change any more.
    pub fn add(&mut self, samples: [&[u8]; 3]) {
        self.margins.luma.add(&mut self.luma, samples[0]);
        for (i, growing) in self.chroma.iter_mut().enumerate() {
            self.margins.chroma[i].add(growing, samples[1 + i]);
        }
    }
}

impl Drop for Filler {
    fn drop(&mut self) {
        self.margins.luma.give_up(&mut self.luma);
        for (chroma, growing) in self.margins.chroma.iter().zip(&mut self.chroma) {
            chroma.give_up(growing);
        }
    }
}

impl Chroma {
    /// Puts what a vector leads to from a block into rows of 16 samples. `area` is that of
    /// luma.
    pub fn predict(&self, area: Area, vector: MotionVector, out: &mut [u8; 256]) {
        let (x, y) = (i32::from(vector.x), i32::from(vector.y));
        let ([samples], at) =
            self.place(area.x as i32 / 2 + (x >> 3), area.y as i32 / 2 + (y >> 3));
        let samples = Block {
            samples: &samples[at..],
            stride: self.stride,
        };
        let fraction = ((x & 7) as u16, (y & 7) as u16);
        match area.width {
            16 => interpolate::<8>(samples, fraction, area.height / 2, out),
            8 => interpolate::<4>(samples, fraction, area.height / 2, out),
            _ => interpolate::<2>(samples, fraction, area.height / 2, out),
        }
    }
}

/// Clause 8.4.2.2.2, with fractions in eighths of a sample.
#[inline(never)]
fn interpolate<const W: usize>(
    samples: Block,
    (x, y): (u16, u16),
    height: usize,
    out: &mut [u8; 256],
) {
    let rows = out.chunks_exact_mut(16).take(height).enumerate();
    if (x, y) == (0, 0) {
        for (i, out) in rows {
            out[..W].copy_from_slice(samples.row::<W>(i));
        }
        return;
    }
    let (right, below) = (samples.from(1, 0), samples.from(0, 1));
    let both = samples.from(1, 1);
    let weights = [(8 - x) * (8 - y), x * (8 - y), (8 - x) * y, x * y];
    for (i, out) in rows {
        let (a, b) = (samples.row::<W>(i), right.row::<W>(i));
        let (c, d) = (below.row::<W>(i), both.row::<W>(i));
        let out: &mut [u8; W] = out.first_chunk_mut().expect("rows of 16 samples");
        for x in 0..W {
            let sum = weights[0] * u16::from(a[x])
                + weights[1] * u16::from(b[x])
                + weights[2] * u16::from(c[x])
                + weights[3] * u16::from(d[x]);
            out[x] = ((sum + 32) >> 6) as u8;
        }
    }
}

impl Interpolated {
    /// Width and height of the picture.
    pub fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// A block that starts at a whole sample, which can be outside the picture.
    #[inline]
    pub fn whole(&self, (x, y): (i32, i32)) -> Block<'_> {
        let (part, at) = self.place(x, y);
        Block {
            samples: &part[WHOLE][at..],
            stride: self.stride,
        }
    }

    /// The block or the two blocks that a vector leads to from a block. Of two, the average
    /// counts.
    #[inline]
    pub fn nearest(&self, area: Area, vector: MotionVector) -> (Block<'_>, Option<Block<'_>>) {
        let (x, y) = (i32::from(vector.x), i32::from(vector.y));
        let stride = self.stride;
        let (part, at) = self.place(area.x as i32 + (x >> 2), area.y as i32 + (y >> 2));
        let [first, second] = NEAREST[((y & 3) * 4 + (x & 3)) as usize];
        let samples = |(plane, right, below): (usize, usize, usize)| Block {
            samples: &part[plane][at + below * stride + right..],
            stride,
        };
        let is_single = first == second;
        (samples(first), (!is_single).then(|| samples(second)))
    }

    /// What a vector leads to from a block. `buffer` is for what is in none of the planes.
    #[inline]
    pub fn block<'a>(
        &'a self,
        area: Area,
        vector: MotionVector,
        buffer: &'a mut [u8; 256],
    ) -> Block<'a> {
        let (first, second) = self.nearest(area, vector);
        let Some(second) = second else {
            return first;
        };
        match area.width {
            16 => average::<16>(first, second, area.height, buffer),
            8 => average::<8>(first, second, area.height, buffer),
            _ => average::<4>(first, second, area.height, buffer),
        }
        Block {
            samples: buffer,
            stride: 16,
        }
    }

    /// The same in rows of 16, for changing it.
    pub fn copy(&self, area: Area, vector: MotionVector, out: &mut [u8; 256]) {
        let mut buffer = [0; 256];
        let block = self.block(area, vector, &mut buffer);
        for (y, out) in out.chunks_exact_mut(16).take(area.height).enumerate() {
            out[..area.width].copy_from_slice(&block.samples[y * block.stride..][..area.width]);
        }
    }
}

fn average<const W: usize>(a: Block, b: Block, height: usize, out: &mut [u8; 256]) {
    for (y, out) in out.chunks_exact_mut(16).take(height).enumerate() {
        let (a, b) = (a.row::<W>(y), b.row::<W>(y));
        for x in 0..W {
            out[x] = u8::average(a[x], b[x]);
        }
    }
}

/// The samples half a sample to the right of a row. At the ends there are none.
fn filter_row(row: &[u8], out: &mut [u8]) {
    let count = row.len() - 5;
    let [a, b, c, d, e, f] = [0, 1, 2, 3, 4, 5].map(|i| &row[i..][..count]);
    for (i, out) in out[2..][..count].iter_mut().enumerate() {
        *out = u8::round(u8::six_tap([a[i], b[i], c[i], d[i], e[i], f[i]]), 8);
    }
}

/// The samples half a sample below the third of six rows, and the sums that they are
/// rounded from.
fn filter_column(rows: [&[u8]; 6], sums: &mut [i16], out: &mut [u8]) {
    let count = out.len();
    let [a, b, c, d, e, f] = rows.map(|row| &row[..count]);
    for (i, (sum, out)) in sums[..count].iter_mut().zip(out).enumerate() {
        *sum = u8::six_tap([a[i], b[i], c[i], d[i], e[i], f[i]]);
        *out = u8::round(*sum, 8);
    }
}

/// The samples half a sample to the right of those that have these sums.
fn filter_sums(sums: &[i16], out: &mut [u8]) {
    let count = sums.len() - 5;
    let [a, b, c, d, e, f] = [0, 1, 2, 3, 4, 5].map(|i| &sums[i..][..count]);
    for (i, out) in out[2..][..count].iter_mut().enumerate() {
        let (outer, middle, inner) = (a[i] + f[i], b[i] + e[i], c[i] + d[i]);
        // This is (outer - 5 * middle + 20 * inner + 512) >> 10 without more than 16 bits.
        // Where a sum is at the limit, the result is at one as well.
        let quarter = ((outer - middle) >> 2) - middle;
        let sixteenth = (quarter.saturating_add(inner) >> 2) + inner;
        *out = ((sixteenth + 32) >> 6).clamp(0, 255) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inter::{Lines, predict_planes};
    use crate::recovery::Damage;
    use crate::sample::{Format, Planes};
    use crate::shared::{Publisher, SharedPicture, View};

    /// Compares with the prediction of the decoder, also far outside the picture.
    #[test]
    fn blocks_are_those_of_the_decoder() {
        for height in [16, 32, 48, 64, 80, 192] {
            check_blocks(48, height);
        }
    }

    fn check_blocks(width: usize, height: usize) {
        let mut seed = 1u32;
        let mut random = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        let mut samples: Vec<u8> = (0..width * height).map(|_| random() as u8).collect();
        // Only black and white, for sums at the limits.
        for sample in &mut samples[..width * 8] {
            *sample = if *sample < 128 { 0 } else { 255 };
        }
        let format = Format {
            luma_depth: 8,
            chroma_depth: 8,
            ..Format::default()
        };
        let chroma: Vec<u8> = (0..width * height / 4).map(|_| random() as u8).collect();
        let whole = Interpolated::new(&samples, width, height);
        let in_parts = Arc::new(Margins::in_parts(width, height));
        let mut filler = Filler::new(in_parts.clone());
        let lines = [0, height / 2 - 6, height / 2 + 2, height];
        for lines in lines.windows(2) {
            let luma = &samples[lines[0] * width..lines[1] * width];
            let chroma = &chroma[lines[0] * width / 4..lines[1] * width / 4];
            filler.add([luma, chroma, chroma]);
        }
        let picture = SharedPicture::new((width, height), format, false, false);
        let mut publisher = Publisher::new(Arc::new(picture), Damage::NONE);
        let view = View::whole(publisher.picture().clone());
        publisher.publish_rest(Planes::Eight([samples, chroma.clone(), chroma]), Vec::new());

        let sizes = [(16, 16), (16, 8), (8, 16), (8, 8), (8, 4), (4, 8), (4, 4)];
        for i in 0..4_000 {
            let (block_width, block_height) = sizes[i % sizes.len()];
            let area = Area {
                x: random() as usize % (width - block_width + 1) / 4 * 4,
                y: random() as usize % (height - block_height + 1) / 4 * 4,
                width: block_width,
                height: block_height,
            };
            let range = if i % 9 == 0 { 2000 } else { 300 };
            let [x, y] = [0; 2].map(|_| (random() % (2 * range)) as i16 - range as i16);
            let vector = MotionVector { x, y };
            let mut out = [0; 256];
            let mut same = [0; 256];
            whole.copy(area, vector, &mut same);
            in_parts.luma.copy(area, vector, &mut out);
            assert_eq!(out, same);
            let mut planes = [const { Vec::new() }; 3].map(|_: Vec<u8>| vec![0; width * height]);
            let lines = Lines {
                start: 0,
                stride: width,
            };
            let sources = [Some((&view, vector, 0)), None];
            predict_planes(&mut planes, format, lines, area, sources, None);
            let check = |out: &[u8; 256], plane: usize, shift: usize| {
                let (x, width) = (area.x >> shift, width >> shift);
                for y in 0..block_height >> shift {
                    let expected = &planes[plane][((area.y >> shift) + y) * width + x..];
                    let len = block_width >> shift;
                    let out = &out[y * 16..][..len];
                    assert_eq!(out, &expected[..len], "{plane} {area:?} {vector:?}");
                }
            };
            check(&out, 0, 0);
            in_parts.chroma[0].predict(area, vector, &mut out);
            check(&out, 1, 1);
        }
    }
}
