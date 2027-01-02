//! Samples of pictures that others are predicted from, with margins around them. Luma has
//! the samples at half positions as well (clause 8.4.2.2.1). So the motion search finds all
//! of them ready, or takes the average of two.

use super::cost::Block;
use crate::inter::{Area, MotionVector};
use crate::sample::Sample;

/// How many samples there are around a plane on each side. They are the same as those at
/// its edge.
const MARGIN: usize = 32;

/// How far before the first row or column of a plane a block can start, and how far after
/// the last one. All blocks that are further out look the same as there.
const OUTSIDE: [i32; 2] = [24, 8];

/// The planes, by the places of their samples.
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

/// Where the samples of a plane with margins are.
#[derive(Clone, Copy)]
struct Layout {
    width: usize,
    height: usize,
    stride: usize,
}

impl Layout {
    fn new(width: usize, height: usize) -> Layout {
        Layout {
            width,
            height,
            stride: width + 2 * MARGIN,
        }
    }

    /// How many lines there are with the margins.
    fn lines(self) -> usize {
        self.height + 2 * MARGIN
    }

    /// Index of a sample, or of one that is the start of a block that looks the same.
    #[inline]
    fn index(self, x: i32, y: i32) -> usize {
        let limit = |at: i32, size: usize| {
            let at = at.clamp(-OUTSIDE[0], size as i32 + OUTSIDE[1]);
            (at + MARGIN as i32) as usize
        };
        limit(y, self.height) * self.stride + limit(x, self.width)
    }

    /// Adds lines to a plane with margins, as soon as the first `count` of the picture are
    /// complete. `samples` are those of the picture without any padding.
    fn extend(self, plane: &mut Vec<u8>, samples: &[u8], count: usize) {
        let Layout {
            width,
            height,
            stride,
        } = self;
        let end = match count == height {
            true => self.lines(),
            false => MARGIN + count,
        };
        for line in plane.len() / stride..end {
            let y = line.saturating_sub(MARGIN).min(height - 1);
            let row = &samples[y * width..][..width];
            plane.resize(line * stride + MARGIN, row[0]);
            plane.extend_from_slice(row);
            plane.resize((line + 1) * stride, row[width - 1]);
        }
    }

    /// An empty plane with room for all lines.
    fn plane(self) -> Vec<u8> {
        Vec::with_capacity(self.stride * self.lines())
    }
}

/// Cb or Cr of a picture.
pub(super) struct Chroma {
    layout: Layout,
    samples: Vec<u8>,
}

impl Chroma {
    /// One without any samples yet.
    pub fn empty(width: usize, height: usize) -> Chroma {
        let layout = Layout::new(width, height);
        Chroma {
            layout,
            samples: layout.plane(),
        }
    }

    /// See [`Interpolated::extend`].
    pub fn extend(&mut self, samples: &[u8], count: usize) {
        self.layout.extend(&mut self.samples, samples, count);
    }

    /// Puts what a vector leads to from a block into rows of 16 samples. `area` is that of
    /// luma.
    pub fn predict(&self, area: Area, vector: MotionVector, out: &mut [u8; 256]) {
        let (x, y) = (i32::from(vector.x), i32::from(vector.y));
        let at = (area.x as i32 / 2 + (x >> 3), area.y as i32 / 2 + (y >> 3));
        let samples = Block {
            samples: &self.samples[self.layout.index(at.0, at.1)..],
            stride: self.layout.stride,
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

/// Luma of a picture.
pub(super) struct Interpolated {
    layout: Layout,
    /// The samples themselves, those half a sample to the right of them, those half a
    /// sample below, and those with both.
    planes: [Vec<u8>; 4],
}

impl Interpolated {
    /// `samples` are those of a picture without any padding.
    pub fn new(samples: &[u8], width: usize, height: usize) -> Interpolated {
        let mut interpolated = Interpolated::empty(width, height);
        interpolated.extend(samples, height);
        interpolated
    }

    /// One without any samples yet.
    pub fn empty(width: usize, height: usize) -> Interpolated {
        let layout = Layout::new(width, height);
        Interpolated {
            layout,
            planes: [(); 4].map(|()| layout.plane()),
        }
    }

    /// Takes over what is new since the last time. The first `count` lines of the picture
    /// are complete, and do not change any more. All of them have to come in the end.
    pub fn extend(&mut self, samples: &[u8], count: usize) {
        let Layout { stride, .. } = self.layout;
        let [whole, right, below, centre] = &mut self.planes;
        self.layout.extend(whole, samples, count);
        // The filter needs two rows before and three after each. No block gets so far out
        // that it would matter at the edges.
        let lines = whole.len() / stride;
        let end = match lines == self.layout.lines() {
            true => lines,
            false => lines - 3,
        };
        let mut sums = vec![0; stride];
        for line in right.len() / stride..end {
            for plane in [&mut *right, &mut *below, &mut *centre] {
                plane.resize((line + 1) * stride, 0);
            }
            if line < 2 || line + 3 >= lines {
                continue;
            }
            let row = |y: usize| &whole[y * stride..][..stride];
            let out = line * stride..(line + 1) * stride;
            filter_row(row(line), &mut right[out.clone()]);
            let rows = [-2, -1, 0, 1, 2, 3].map(|y| row(line.wrapping_add_signed(y)));
            filter_column(rows, &mut sums, &mut below[out.clone()]);
            filter_sums(&sums, &mut centre[out]);
        }
    }

    /// Width and height of the picture.
    pub fn size(&self) -> (usize, usize) {
        (self.layout.width, self.layout.height)
    }

    /// The rows of the picture itself.
    pub fn rows(&self) -> impl Iterator<Item = &[u8]> {
        let Layout {
            width,
            height,
            stride,
        } = self.layout;
        let lines = self.planes[WHOLE].chunks_exact(stride).skip(MARGIN);
        lines.take(height).map(move |line| &line[MARGIN..][..width])
    }

    /// A block that starts at a whole sample, which can be outside the picture.
    #[inline]
    pub fn whole(&self, (x, y): (i32, i32)) -> Block<'_> {
        Block {
            samples: &self.planes[WHOLE][self.layout.index(x, y)..],
            stride: self.layout.stride,
        }
    }

    /// The block or the two blocks that a vector leads to from a block. Of two, the average
    /// counts.
    #[inline]
    pub fn nearest(&self, area: Area, vector: MotionVector) -> (Block<'_>, Option<Block<'_>>) {
        let (x, y) = (i32::from(vector.x), i32::from(vector.y));
        let stride = self.layout.stride;
        let at = self
            .layout
            .index(area.x as i32 + (x >> 2), area.y as i32 + (y >> 2));
        let [first, second] = NEAREST[((y & 3) * 4 + (x & 3)) as usize];
        let samples = |(plane, right, below): (usize, usize, usize)| Block {
            samples: &self.planes[plane][at + below * stride + right..],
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
    use std::sync::Arc;

    /// Compares with the prediction of the decoder, also far outside the picture.
    #[test]
    fn blocks_are_those_of_the_decoder() {
        let (width, height) = (48, 32);
        let mut seed = 1u32;
        let mut random = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        let mut samples: Vec<u8> = (0..width * height).map(|_| random() as u8).collect();
        // Only black and white, for sums at the limits.
        for sample in &mut samples[..width * 16] {
            *sample = if *sample < 128 { 0 } else { 255 };
        }
        let format = Format {
            luma_depth: 8,
            chroma_depth: 8,
            ..Format::default()
        };
        let chroma: Vec<u8> = (0..width * height / 4).map(|_| random() as u8).collect();
        let interpolated = Interpolated::new(&samples, width, height);
        let mut bilinear = Chroma::empty(width / 2, height / 2);
        bilinear.extend(&chroma, height / 2);
        let picture = SharedPicture::new((width, height), format, false, false);
        let mut publisher = Publisher::new(Arc::new(picture), Damage::NONE);
        let view = View::whole(publisher.picture().clone());
        publisher.publish_rest(Planes::Eight([samples, chroma.clone(), chroma]), Vec::new());

        let sizes = [(16, 16), (16, 8), (8, 16), (8, 8), (8, 4), (4, 8), (4, 4)];
        for i in 0..20_000 {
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
            interpolated.copy(area, vector, &mut out);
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
            bilinear.predict(area, vector, &mut out);
            check(&out, 1, 1);
        }
    }
}
