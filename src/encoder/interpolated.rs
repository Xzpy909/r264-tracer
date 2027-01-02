//! Luma of pictures that others are predicted from, with margins around them and with the
//! samples at half positions (clause 8.4.2.2.1). So the motion search finds all of them
//! ready, or takes the average of two.

use super::cost::Block;
use crate::inter::{Area, MotionVector};
use crate::sample::Sample;

/// How many samples there are around the picture on each side. They are the same as those
/// at its edge.
const MARGIN: usize = 32;

/// How far before the first row or column of the picture a block can start, and how far
/// after the last one. All blocks that are further out look the same as there.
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

pub(super) struct Interpolated {
    /// Size of the picture.
    pub width: usize,
    pub height: usize,
    stride: usize,
    /// The samples themselves, those half a sample to the right of them, those half a
    /// sample below, and those with both.
    planes: [Vec<u8>; 4],
}

impl Interpolated {
    /// `samples` are those of a picture without any padding.
    pub fn new(samples: &[u8], width: usize, height: usize) -> Interpolated {
        let stride = width + 2 * MARGIN;
        let lines = height + 2 * MARGIN;
        let mut whole = Vec::with_capacity(stride * lines);
        for line in 0..lines {
            let y = line.saturating_sub(MARGIN).min(height - 1);
            let row = &samples[y * width..][..width];
            whole.resize(line * stride + MARGIN, row[0]);
            whole.extend_from_slice(row);
            whole.resize((line + 1) * stride, row[width - 1]);
        }
        let mut right = vec![0; stride * lines];
        let mut below = vec![0; stride * lines];
        let mut centre = vec![0; stride * lines];
        let mut sums = vec![0; stride];
        // The filter needs two rows before and three after each. No block gets that far
        // out.
        for line in 2..lines - 3 {
            let row = |y: usize| &whole[y * stride..][..stride];
            let out = line * stride..(line + 1) * stride;
            filter_row(row(line), &mut right[out.clone()]);
            let rows = [-2, -1, 0, 1, 2, 3].map(|y| row(line.wrapping_add_signed(y)));
            filter_column(rows, &mut sums, &mut below[out.clone()]);
            filter_sums(&sums, &mut centre[out]);
        }
        Interpolated {
            width,
            height,
            stride,
            planes: [whole, right, below, centre],
        }
    }

    /// The rows of the picture itself.
    pub fn rows(&self) -> impl Iterator<Item = &[u8]> {
        let lines = self.planes[WHOLE].chunks_exact(self.stride).skip(MARGIN);
        lines
            .take(self.height)
            .map(|line| &line[MARGIN..][..self.width])
    }

    /// Index of a place in each plane.
    #[inline]
    fn index(&self, x: i32, y: i32) -> usize {
        let limit = |at: i32, size: usize| {
            let at = at.clamp(-OUTSIDE[0], size as i32 + OUTSIDE[1]);
            (at + MARGIN as i32) as usize
        };
        limit(y, self.height) * self.stride + limit(x, self.width)
    }

    /// A block that starts at a whole sample, which can be outside the picture.
    #[inline]
    pub fn whole(&self, (x, y): (i32, i32)) -> Block<'_> {
        Block {
            samples: &self.planes[WHOLE][self.index(x, y)..],
            stride: self.stride,
        }
    }

    /// What a vector leads to from a block. `buffer` is for what is in none of the planes.
    #[inline]
    pub fn block<'a>(
        &'a self,
        area: Area,
        vector: MotionVector,
        buffer: &'a mut [u8; 256],
    ) -> Block<'a> {
        let (x, y) = (i32::from(vector.x), i32::from(vector.y));
        let at = self.index(area.x as i32 + (x >> 2), area.y as i32 + (y >> 2));
        let nearest = NEAREST[((y & 3) * 4 + (x & 3)) as usize];
        let [first, second] = nearest.map(|(plane, right, below)| Block {
            samples: &self.planes[plane][at + below * self.stride + right..],
            stride: self.stride,
        });
        if nearest[0] == nearest[1] {
            return first;
        }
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
        let interpolated = Interpolated::new(&samples, width, height);
        let picture = SharedPicture::new((width, height), format, false, false);
        let mut publisher = Publisher::new(Arc::new(picture), Damage::NONE);
        let view = View::whole(publisher.picture().clone());
        let chroma = vec![0; width * height / 4];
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
            for y in 0..block_height {
                let expected = &planes[0][(area.y + y) * width + area.x..][..block_width];
                assert_eq!(
                    &out[y * 16..][..block_width],
                    expected,
                    "{area:?} {vector:?}"
                );
            }
        }
    }
}
