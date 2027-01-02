//! Takes noise out of pictures that others are predicted from.
//!
//! The noise is different in each image. If it stays in a picture, it costs bits there, and then
//! again in those that are predicted from it, because theirs is different. The average of some
//! images, after following the motion, has much less of it.
//!
//! The picture is shown as well, so nothing else may get lost. In dark scenes, faces and thin lines
//! can be as weak as noise. So this first measures how much noise there is, and what differs much
//! more does not count. [`Areas`] then bring back what the quantizer would keep.

use std::sync::Arc;

use super::cost::{Block, Lambda, squares};
use super::interpolated::{Chroma, Interpolated};
use super::job::{self, Task};
use super::keep::{Areas, PRECISION, compare, nearest};
use super::lookahead::Motions;
use super::search::{Method, Search};
use crate::inter::{Area, MotionVector};
use crate::pool::Pool;

/// The limit for the vertical part of vectors, in samples.
const VERTICAL_RANGE: i16 = 512;

/// With noise, at least one of so many blocks is not the same in any other image. If there are
/// fewer, something has changed there. Black bars have no noise.
const CHANGED_PART: usize = 3;

/// One of so many of those has nothing but noise.
const NOISY_PART: usize = 4;

/// How large the square of a difference between samples can be before they count much less,
/// compared to the usual one from noise.
const ABOVE_NOISE: f32 = 32.0;

/// The lowest and the highest limit for it, compared to the square of a step of the quantizer. What
/// is far below a step gets lost anyway, and what is far above it stays even if it is noise.
const LIMITS: [f32; 2] = [0.5, 3.0];

/// How much the samples of the image itself count. Those of others count less.
const OWN: u16 = 256;

/// An image near the one to clean.
pub(super) struct Other {
    /// In whole macroblocks.
    pub planes: Arc<[Vec<u8>; 3]>,
    /// Where each macroblock is in it, in quarters of a sample of images with half the size.
    pub motions: Arc<Motions>,
    /// How much its samples count compared to those of the image itself if they are the same.
    pub weight: f32,
}

/// The same with all that it takes to follow motion.
struct Source {
    luma: Interpolated,
    chroma: [Chroma; 2],
    motions: Arc<Motions>,
    weight: f32,
}

impl Source {
    fn new(other: &Other, (width, height): (usize, usize)) -> Source {
        let [luma, chroma @ ..] = &*other.planes;
        Source {
            luma: Interpolated::new(luma, width * 16, height * 16),
            chroma: chroma.each_ref().map(|samples| {
                let mut chroma = Chroma::empty(width * 8, height * 8);
                chroma.extend(samples, height * 8);
                chroma
            }),
            motions: other.motions.clone(),
            weight: other.weight,
        }
    }
}

/// Where a macroblock is in another image.
#[derive(Clone, Copy)]
struct Found {
    vector: MotionVector,
    /// For each 8x8 block the average of the squares of all differences.
    errors: [f32; 4],
}

/// An image with those near it. It has rows of macroblocks that can be cleaned on their own.
struct Cleaner {
    planes: Arc<[Vec<u8>; 3]>,
    /// In macroblocks.
    size: (usize, usize),
    sources: Vec<Source>,
}

/// Averages an image with others. `size` is in macroblocks, and `step` is that of the quantizer.
pub(super) fn clean(
    planes: &Arc<[Vec<u8>; 3]>,
    others: &Arc<[Other]>,
    size: (usize, usize),
    step: f32,
    pool: Option<&Pool<Task>>,
) -> Arc<[Vec<u8>; 3]> {
    let sources = {
        let others = others.clone();
        job::for_each(others.len(), pool, move |i| Source::new(&others[i], size))
    };
    let cleaner = Arc::new(Cleaner {
        planes: planes.clone(),
        size,
        sources,
    });
    let found: Arc<Vec<Vec<Found>>> = {
        let cleaner = cleaner.clone();
        Arc::new(job::for_each(size.1, pool, move |y| cleaner.follow(y)))
    };
    let noise = cleaner.noise(&found);
    if noise == 0.0 {
        return planes.clone();
    }
    let [lowest, highest] = LIMITS.map(|limit| limit * step * step);
    let tolerance = Tolerance::new((ABOVE_NOISE * noise).clamp(lowest, highest));
    let averages: Arc<Vec<Averages>> = {
        let cleaner = cleaner.clone();
        Arc::new(job::for_each(size.1, pool, move |y| {
            cleaner.average(y, &found[y], &tolerance)
        }))
    };
    let changes = {
        let averages = averages.clone();
        job::for_each(3, pool, move |plane| {
            let differences = averages.iter().flat_map(|row| &row.differences[plane]);
            let width = if plane == 0 { size.0 * 16 } else { size.0 * 8 };
            Areas::new(differences.copied().collect(), width).choose(step)
        })
    };
    let rows = job::for_each(size.1, pool, move |y| {
        [0, 1, 2].map(|plane| {
            let size = if plane == 0 { 16 } else { 8 };
            changes[plane].add_to(&averages[y].samples[plane], y * size)
        })
    });
    Arc::new([0, 1, 2].map(|plane| {
        let rows: Vec<&[u8]> = rows.iter().map(|row| &*row[plane]).collect();
        rows.concat()
    }))
}

/// A row of macroblocks over several images.
struct Averages {
    /// For each plane, [`PRECISION`] times as large as usual.
    samples: [Vec<u16>; 3],
    /// See [`compare`].
    differences: [Vec<f32>; 3],
}

impl Cleaner {
    /// The samples of a plane from a macroblock on.
    fn block(&self, plane: usize, (x, y): (usize, usize)) -> Block<'_> {
        let size = if plane == 0 { 16 } else { 8 };
        let stride = self.size.0 * size;
        Block {
            samples: &self.planes[plane][(y * stride + x) * size..],
            stride,
        }
    }

    /// Finds the macroblocks of a row in the other images. Those in the first one come first.
    fn follow(&self, y: usize) -> Vec<Found> {
        let (width, height) = self.size;
        let mut found = Vec::with_capacity(self.sources.len() * width);
        for source in &self.sources {
            let mut left = MotionVector::default();
            for x in 0..width {
                let (block, area) = (self.block(0, (x, y)), area((x, y)));
                let lambda = Lambda::new(0);
                let search = Search::new(block, &source.luma, area, lambda, VERTICAL_RANGE, left);
                // Those around it can have the better one as well.
                let near = [
                    (x, y),
                    (x.saturating_sub(1), y),
                    ((x + 1).min(width - 1), y),
                    (x, y.saturating_sub(1)),
                    (x, (y + 1).min(height - 1)),
                ];
                let starts = near.map(|(x, y)| {
                    let MotionVector { x, y } = source.motions[y * width + x].0;
                    MotionVector { x: 2 * x, y: 2 * y }
                });
                let (vector, _) = search.run(starts.into_iter(), Method::Simple);
                let mut buffer = [0; 256];
                let other = source.luma.block(area, vector, &mut buffer);
                found.push(Found {
                    vector,
                    errors: [(0, 0), (8, 0), (0, 8), (8, 8)].map(|(x, y)| {
                        squares(block.from(x, y), other.from(x, y), (8, 8)) as f32 / 64.0
                    }),
                });
                left = vector;
            }
        }
        found
    }

    /// How large the square of a difference between images usually is where only the noise is
    /// different.
    fn noise(&self, found: &[Vec<Found>]) -> f32 {
        let width = self.size.0;
        let mut errors: Vec<f32> = Vec::with_capacity(4 * width * found.len());
        for row in found {
            for (x, i) in (0..width).flat_map(|x| [0, 1, 2, 3].map(|i| (x, i))) {
                let found = row.iter().skip(x).step_by(width);
                // Blocks that are the same tell nothing about it.
                let others = found
                    .map(|found| found.errors[i])
                    .filter(|&error| error > 0.0);
                errors.extend(others.reduce(f32::min));
            }
        }
        if errors.len() <= 4 * width * found.len() / CHANGED_PART {
            return 0.0;
        }
        let place = errors.len() / NOISY_PART;
        *errors.select_nth_unstable_by(place, f32::total_cmp).1
    }

    /// Averages a row of macroblocks.
    fn average(&self, y: usize, found: &[Found], tolerance: &Tolerance) -> Averages {
        let width = self.size.0;
        let mut samples = [256, 64, 64].map(|size| vec![0; width * size]);
        for x in 0..width {
            let blocks = [0, 1, 2].map(|plane| self.block(plane, (x, y)));
            let mut luma = Sums::<16>::new();
            let mut chroma = [Sums::<8>::new(), Sums::<8>::new()];
            for (source, found) in self.sources.iter().zip(found.iter().skip(x).step_by(width)) {
                // If a block as a whole differs by more than noise, it shows something else.
                let factors = found.errors.map(|error| {
                    let likeness = likeness(2.0 * error / tolerance.value);
                    (f32::from(OWN) * source.weight * likeness) as u16
                });
                if factors == [0; 4] {
                    continue;
                }
                let mut buffer = [0; 256];
                let other = source.luma.block(area((x, y)), found.vector, &mut buffer);
                luma.add(blocks[0], other, factors, tolerance);
                for (i, sums) in chroma.iter_mut().enumerate() {
                    source.chroma[i].predict(area((x, y)), found.vector, &mut buffer);
                    let other = Block {
                        samples: &buffer,
                        stride: 16,
                    };
                    sums.add(blocks[1 + i], other, factors, tolerance);
                }
            }
            let [all_luma, cb, cr] = &mut samples;
            luma.store(blocks[0], &mut all_luma[x * 16..], width * 16);
            chroma[0].store(blocks[1], &mut cb[x * 8..], width * 8);
            chroma[1].store(blocks[2], &mut cr[x * 8..], width * 8);
        }
        let differences = [0, 1, 2].map(|plane| {
            let Block {
                samples: original,
                stride,
            } = self.block(plane, (0, y));
            let cleaned = &samples[plane];
            compare(&original[..cleaned.len()], cleaned, stride)
        });
        Averages {
            samples,
            differences,
        }
    }
}

fn area((x, y): (usize, usize)) -> Area {
    Area {
        x: x * 16,
        y: y * 16,
        width: 16,
        height: 16,
    }
}

/// How much something counts that is off by a square that many times as large as the tolerance. It
/// is close to `exp(-error)`, but without a tail.
fn likeness(error: f32) -> f32 {
    let root = (1.0 - error / 4.0).max(0.0);
    (root * root) * (root * root)
}

/// A square of a difference between samples with which they still count. This has what it takes to
/// find out [`likeness`] with numbers of 16 bits.
struct Tolerance {
    value: f32,
    /// Squares are divided by 2 to this power.
    shift: u32,
    /// Those that do not count any more, after that.
    most: u16,
    /// Turns them into numbers up to 255, after another division by 256.
    scale: u16,
}

impl Tolerance {
    fn new(value: f32) -> Tolerance {
        // With more, the sums of a few images would not fit into 16 bits.
        let most = (4.0 * value).clamp(1.0, 36_000.0) as u16;
        let shift = most.ilog2().saturating_sub(7);
        Tolerance {
            value,
            shift,
            most: most >> shift,
            scale: u16::MAX / (most >> shift),
        }
    }
}

/// For each place of a block with `W` rows and columns: the sum of how much the samples of several
/// images are larger than those of the image itself, by how much they count, and the sum of that.
struct Sums<const W: usize> {
    totals: [[i16; W]; W],
    weights: [[u16; W]; W],
}

impl<const W: usize> Sums<W> {
    fn new() -> Sums<W> {
        Sums {
            totals: [[0; W]; W],
            weights: [[OWN; W]; W],
        }
    }

    /// Adds the samples of another image. Each quarter of them counts by a factor, and those that
    /// are different count less.
    #[inline(never)]
    fn add(&mut self, source: Block, other: Block, factors: [u16; 4], tolerance: &Tolerance) {
        let &Tolerance {
            shift, most, scale, ..
        } = tolerance;
        for (y, (totals, weights)) in self.totals.iter_mut().zip(&mut self.weights).enumerate() {
            let [left, right] = [0, 1].map(|x| factors[y * 2 / W * 2 + x]);
            let factors: [u16; W] = std::array::from_fn(|x| if x < W / 2 { left } else { right });
            let (a, b) = (source.row::<W>(y), other.row::<W>(y));
            for x in 0..W {
                let difference = i16::from(b[x]) - i16::from(a[x]);
                let square = difference.wrapping_mul(difference) as u16;
                // See `likeness`, here in units of 1/256.
                let error = ((square >> shift).min(most) * scale) >> 8;
                let root = 255 - error;
                let root = (root * root) >> 8;
                let weight = (((root * root) >> 8) * factors[x]) >> 8;
                totals[x] += weight as i16 * difference;
                weights[x] += weight;
            }
        }
    }

    /// Puts the averages into rows that are `stride` apart.
    #[inline(never)]
    fn store(&self, source: Block, output: &mut [u16], stride: usize) {
        for (y, (totals, weights)) in self.totals.iter().zip(&self.weights).enumerate() {
            let a = source.row::<W>(y);
            let output = output[y * stride..].first_chunk_mut::<W>();
            let output = output.expect("blocks are complete");
            for x in 0..W {
                let change = f32::from(PRECISION) * f32::from(totals[x]) / f32::from(weights[x]);
                output[x] = (PRECISION * u16::from(a[x])).wrapping_add_signed(nearest(change));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// In macroblocks.
    const SIZE: (usize, usize) = (6, 4);

    type Planes = Arc<[Vec<u8>; 3]>;

    /// Something with a texture that moves by 3 samples to the right and 2 up with each image.
    fn texture(x: usize, y: usize, number: usize) -> f32 {
        let (x, y) = ((x + 30 - 3 * number) as f32, (y + 2 * number) as f32);
        120.0 + 40.0 * (x / 5.0).sin() * (y / 7.0).cos() + 15.0 * ((x + 2.0 * y) / 3.0).sin()
    }

    fn planes(luma: impl FnMut((usize, usize)) -> f32) -> Planes {
        let (width, height) = (SIZE.0 * 16, SIZE.1 * 16);
        let places = (0..height).flat_map(|y| (0..width).map(move |x| (x, y)));
        let luma = places
            .map(luma)
            .map(|sample| sample.round() as u8)
            .collect();
        Arc::new([
            luma,
            vec![90; width * height / 4],
            vec![150; width * height / 4],
        ])
    }

    /// Whole numbers from -5 to 5 without any order.
    fn noise() -> impl FnMut() -> f32 {
        let mut seed = 1u32;
        move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 16) % 11) as f32 - 5.0
        }
    }

    /// The others have everything moved by multiples of a vector.
    fn cleaned(planes: &Planes, others: &[(Planes, i16)]) -> Planes {
        let others = others.iter().map(|(planes, distance)| {
            // In quarters of a sample of small images.
            let vector = MotionVector {
                x: 6 * distance,
                y: -4 * distance,
            };
            Other {
                planes: planes.clone(),
                motions: Arc::new(vec![(vector, 0); SIZE.0 * SIZE.1]),
                weight: 0.8,
            }
        });
        clean(planes, &others.collect(), SIZE, 8.0, None)
    }

    /// The average of the squares of the differences, without the parts that move in and out.
    fn error(planes: &Planes, number: usize) -> f32 {
        let (width, height) = (SIZE.0 * 16, SIZE.1 * 16);
        let places = (8..height - 8).flat_map(|y| (8..width - 8).map(move |x| (x, y)));
        let squares = places
            .clone()
            .map(|(x, y)| (f32::from(planes[0][y * width + x]) - texture(x, y, number)).powi(2));
        squares.sum::<f32>() / places.count() as f32
    }

    #[test]
    fn noise_goes() {
        let mut noise = noise();
        let images = [0, 1, 2, 3, 4];
        let images = images.map(|i| planes(|(x, y)| texture(x, y, i) + noise()));
        let others = [(0, -2), (1, -1), (3, 1), (4, 2)];
        let others = others.map(|(i, distance)| (images[i].clone(), distance));
        let cleaned = cleaned(&images[2], &others);
        let (before, after) = (error(&images[2], 2), error(&cleaned, 2));
        assert!(before > 9.5, "{before}");
        assert!(after < 0.35 * before, "{after} instead of {before}");
    }

    /// Samples count less the more they differ, and the sums fit into 16 bits.
    #[test]
    fn averages_are_right() {
        let original = [0; 256];
        let others: [u8; 256] = std::array::from_fn(|i| i as u8);
        let [original, other] = [&original, &others].map(|samples| Block {
            samples,
            stride: 16,
        });
        let factors = [204, 204, 163, 163];
        let all: u16 = factors.iter().sum();
        for tolerance in [1.0, 40.0, 1_000.0, 9_000.0, 100_000.0] {
            let limits = Tolerance::new(tolerance);
            let mut sums = Sums::<16>::new();
            for factor in factors {
                sums.add(original, other, [factor; 4], &limits);
            }
            let mut averages = [0; 256];
            sums.store(original, &mut averages, 16);
            // This is the highest one it can have.
            let tolerance = tolerance.min(9_000.0);
            for (&sample, average) in others.iter().zip(averages) {
                let sample = f32::from(sample);
                let weight = f32::from(all) * likeness(sample * sample / tolerance);
                let expected = sample * weight / (f32::from(OWN) + weight);
                let average = f32::from(average) / f32::from(PRECISION);
                let error = (average - expected).abs();
                assert!(
                    error < 0.1 + sample / 40.0,
                    "{average} instead of {expected}"
                );
            }
        }
    }

    /// Images that are the same have no noise, so what is only in one of them stays.
    #[test]
    fn everything_else_stays() {
        let same = planes(|(x, y)| texture(x, y, 0));
        let with_square = planes(|(x, y)| {
            let is_inside = (20..37).contains(&x) && (10..29).contains(&y);
            texture(x, y, 0) + if is_inside { 12.0 } else { 0.0 }
        });
        let others = [(same.clone(), 0), (same.clone(), 0)];
        assert!(cleaned(&same, &others) == same);
        let result = cleaned(&with_square, &others);
        assert!(result == with_square);
    }
}
