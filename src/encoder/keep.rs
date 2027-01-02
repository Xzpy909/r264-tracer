//! Gives a picture back what was more than noise when it was cleaned.
//!
//! There is not much noise in the average of an area. So if cleaning has changed such an average a
//! lot, it was something else: the light, a colour, or something that has moved in another way than
//! it seemed. Small changes do not matter, because the quantizer loses them anyway. Everything else
//! would be visible, so it comes back.
//!
//! Videos that have been encoded before can have noise in large blotches, which also changes the
//! averages. But it does so all over the picture, and in each area in another way. So the changes
//! have to be larger than the usual ones between an area and those around it.

use std::slice::ChunksExact;

/// Cleaned samples are so many times as large, so that they are only rounded at the end.
pub(super) const PRECISION: u16 = 16;

/// The smallest areas have so many samples on each side.
const CELL: usize = 4;

/// The areas have so many sizes, each twice as large as the one before.
const SIZES: usize = 4;

/// Without a quantizer, half of a difference comes back if its square is so many times as large as
/// the usual one. In noise, this is three times the standard deviation.
const ABOVE_NOISE: f32 = 25.0;

/// Noise changes at least so many of the areas. What changes fewer of them is something else.
const NOISY_PART: f32 = 0.6;

/// How much the next area counts for each sample of one, in eighths.
const SHARES: [i16; CELL] = [3, 1, 1, 3];

/// A number for each area of a plane.
pub(super) struct Areas {
    width: usize,
    /// In rows from top to bottom.
    values: Vec<f32>,
}

impl Areas {
    /// Those of a plane that is this many samples wide, in rows from top to bottom. See
    /// [`compare`].
    pub fn new(values: Vec<f32>, width: usize) -> Areas {
        Areas {
            width: width / CELL,
            values,
        }
    }

    fn rows(&self) -> ChunksExact<'_, f32> {
        self.values.chunks_exact(self.width)
    }

    /// The row with this number, and the one before or after it. At the edges there is no other.
    fn row_and_next(&self, row: usize, is_before: bool) -> [&[f32]; 2] {
        let next = match is_before {
            true => row.saturating_sub(1),
            false => (row + 1).min(self.values.len() / self.width - 1),
        };
        [row, next].map(|row| &self.values[row * self.width..][..self.width])
    }

    /// The averages of areas that are twice as large. The last ones can be incomplete.
    fn halve(&self) -> Areas {
        let mut values = Vec::with_capacity(self.values.len().div_ceil(4));
        for rows in self.values.chunks(2 * self.width) {
            let (above, below) = rows.split_at(self.width);
            let below = if below.is_empty() { above } else { below };
            for (above, below) in above.chunks(2).zip(below.chunks(2)) {
                let last = above.len() - 1;
                let sum = (above[0] + above[last]) + (below[0] + below[last]);
                values.push(0.25 * sum);
            }
        }
        Areas {
            width: self.width.div_ceil(2),
            values,
        }
    }

    /// Splits each area into four. Each of these is closer to some of the areas around it, so it
    /// gets a part of their values. There are `height` rows with `width` of them.
    fn double(&self, width: usize, height: usize) -> Areas {
        let mut values = Vec::with_capacity((width + 1) * height);
        // With one more at each end.
        let mut line = vec![0.0; self.width + 2];
        for y in 0..height {
            let [own, next] = self.row_and_next(y / 2, y % 2 == 0);
            for (value, (own, next)) in line[1..].iter_mut().zip(own.iter().zip(next)) {
                *value = 0.75 * own + 0.25 * next;
            }
            (line[0], line[self.width + 1]) = (line[1], line[self.width]);
            for near in line.windows(3) {
                values.push(0.75 * near[1] + 0.25 * near[0]);
                values.push(0.75 * near[1] + 0.25 * near[2]);
            }
            values.truncate((y + 1) * width);
        }
        Areas { width, values }
    }

    /// The variance that noise gives to these values: the median for the areas that have another
    /// one next to them. Those that have not changed at all do not count, such as black bars.
    fn usual_square(&self) -> f32 {
        let pairs = self.rows().flat_map(|row| row.chunks_exact(2));
        let changed = pairs.clone().filter(|pair| pair[0] != 0.0);
        let squares = changed.map(|pair| (pair[0] - pair[1]).powi(2) / 2.0);
        let mut squares: Vec<f32> = squares.collect();
        if squares.len() as f32 <= NOISY_PART * pairs.count() as f32 {
            return 0.0;
        }
        let middle = squares.len() / 2;
        *squares.select_nth_unstable_by(middle, f32::total_cmp).1
    }

    /// Decides what comes back in each of the smallest areas, if these are the average differences
    /// there. `step` is that of the quantizer.
    pub fn choose(self, step: f32) -> Areas {
        let mut sizes = vec![self];
        for i in 1..SIZES {
            sizes.push(sizes[i - 1].halve());
        }
        let mut chosen: Option<Areas> = None;
        let mut usual = 0.0_f32;
        for (i, mut differences) in sizes.into_iter().enumerate().rev() {
            let (width, height) = (differences.width, differences.rows().len());
            let known = match &chosen {
                Some(larger) => larger.double(width, height).values,
                None => vec![0.0; width * height],
            };
            // Large blotches of noise are also there in smaller areas, where they look the same
            // all around.
            usual = usual.max(differences.usual_square());
            // In a transform of this area, the difference would be as large as a step.
            let limit = (step / (CELL << i) as f32).powi(2) + ABOVE_NOISE * usual;
            for (value, known) in differences.values.iter_mut().zip(known) {
                let rest = *value - known;
                let square = rest * rest / limit;
                *value = known + rest * (square / (1.0 + square));
            }
            chosen = Some(differences);
        }
        chosen.expect("there are several sizes")
    }

    /// Adds these values to cleaned samples, and gives them their usual size. `y` is the row of the
    /// first ones in the plane.
    pub fn add_to(&self, cleaned: &[u16], y: usize) -> Vec<u8> {
        let row = y / CELL;
        let stride = self.width * CELL;
        let mut output = vec![0; cleaned.len()];
        // With one more at each end.
        let mut values = vec![0; self.width + 2];
        let lines = output.chunks_exact_mut(stride);
        for (y, (output, cleaned)) in lines.zip(cleaned.chunks_exact(stride)).enumerate() {
            let place = y % CELL;
            let [own, next] = self.row_and_next(row + y / CELL, place < CELL / 2);
            let share = f32::from(SHARES[place]) / 8.0;
            for (value, (own, next)) in values[1..].iter_mut().zip(own.iter().zip(next)) {
                *value = nearest(f32::from(PRECISION) * (own + share * (next - own)));
            }
            (values[0], values[self.width + 1]) = (values[1], values[self.width]);
            change(&values, cleaned, output);
        }
        output
    }
}

/// The nearest integer, which has to fit. It is in the lowest bits after an addition that leaves no
/// room for anything smaller.
pub(super) fn nearest(value: f32) -> i16 {
    (value + 12_582_912.0).to_bits() as i16
}

/// How much larger the original samples are on average, for some rows of areas.
pub(super) fn compare(original: &[u8], cleaned: &[u16], stride: usize) -> Vec<f32> {
    let bands = original.chunks_exact(CELL * stride);
    let bands = bands.zip(cleaned.chunks_exact(CELL * stride));
    let mut output = Vec::with_capacity(original.len() / (CELL * CELL));
    for (original, cleaned) in bands {
        let mut sums = vec![0i16; stride];
        let lines = original.chunks_exact(stride);
        for (original, cleaned) in lines.zip(cleaned.chunks_exact(stride)) {
            for (sum, (&original, &cleaned)) in sums.iter_mut().zip(original.iter().zip(cleaned)) {
                *sum += (PRECISION * u16::from(original)) as i16 - cleaned as i16;
            }
        }
        output.extend(sums.chunks_exact(CELL).map(|sums| {
            let sum: i32 = sums.iter().map(|&sum| i32::from(sum)).sum();
            sum as f32 / (usize::from(PRECISION) * CELL * CELL) as f32
        }));
    }
    output
}

/// Adds changes to a row of cleaned samples, and rounds them. `values` has one for each area, and
/// one more at each end. They are [`PRECISION`] times as large as well.
fn change(values: &[i16], cleaned: &[u16], output: &mut [u8]) {
    const AT_ONCE: usize = 4;
    let parts = output.chunks_mut(AT_ONCE * CELL);
    for (i, (output, cleaned)) in parts.zip(cleaned.chunks(AT_ONCE * CELL)).enumerate() {
        let values = &values[i * AT_ONCE..][..output.len() / CELL + 2];
        let mut changes = [0; AT_ONCE * CELL];
        // Most of them are nothing.
        if values.iter().any(|&value| value != 0) {
            for (near, changes) in values.windows(3).zip(changes.chunks_exact_mut(CELL)) {
                for (x, change) in changes.iter_mut().enumerate() {
                    let side = near[if x < CELL / 2 { 0 } else { 2 }];
                    *change = near[1] + SHARES[x] * (side - near[1]) / 8;
                }
            }
        }
        for ((output, &cleaned), change) in output.iter_mut().zip(cleaned).zip(changes) {
            let sample = cleaned as i16 + change + PRECISION as i16 / 2;
            *output = (sample >> PRECISION.ilog2()).clamp(0, 255) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIDE: usize = 128;

    fn plane(sample: impl FnMut((usize, usize)) -> u8) -> Vec<u8> {
        let places = (0..SIDE).flat_map(|y| (0..SIDE).map(move |x| (x, y)));
        places.map(sample).collect()
    }

    fn keep_differences(original: &[u8], cleaned: &[u16], width: usize, step: f32) -> Vec<u8> {
        let differences = Areas::new(compare(original, cleaned, width), width);
        differences.choose(step).add_to(cleaned, 0)
    }

    /// Gives a plane back what was more than noise after it was changed.
    fn kept(original: &[u8], cleaned: impl Fn(usize, usize) -> f32, step: f32) -> Vec<u8> {
        let places = (0..SIDE).flat_map(|y| (0..SIDE).map(move |x| (x, y)));
        let cleaned = places.map(|(x, y)| (f32::from(PRECISION) * cleaned(x, y) + 0.5) as u16);
        keep_differences(original, &cleaned.collect::<Vec<_>>(), SIDE, step)
    }

    /// The largest difference to a value in the middle of an area.
    fn largest_error(plane: &[u8], area: [usize; 2], value: u8) -> u8 {
        let middle = area[0] + 6..area[1] - 6;
        let samples = middle
            .clone()
            .flat_map(|y| &plane[y * SIDE..][middle.clone()]);
        samples.map(|sample| sample.abs_diff(value)).max().unwrap()
    }

    /// Numbers from 0 to 8 without any order.
    fn random() -> impl FnMut() -> u8 {
        let mut seed = 1u32;
        move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as u8 % 9
        }
    }

    #[test]
    fn noise_does_not_come_back() {
        let mut random = random();
        let noisy = plane(|_| 96 + random());
        assert_eq!(largest_error(&noisy, [0, SIDE], 100), 4);
        let cleaned = kept(&noisy, |_, _| 100.0, 10.0);
        assert!(largest_error(&cleaned, [0, SIDE], 100) <= 1);
        // Without a change, it stays.
        let same = kept(&noisy, |x, y| noisy[y * SIDE + x].into(), 10.0);
        assert!(same == noisy);
    }

    /// Areas with 8x8 samples that are brighter or darker by up to 4, all over the picture.
    #[test]
    fn blotches_do_not_come_back() {
        let mut random = random();
        let blotches: Vec<u8> = (0..16 * 16).map(|_| 96 + random()).collect();
        let noisy = plane(|(x, y)| blotches[y / 8 * 16 + x / 8]);
        assert_eq!(largest_error(&noisy, [0, SIDE], 100), 4);
        let cleaned = kept(&noisy, |_, _| 100.0, 10.0);
        assert!(largest_error(&cleaned, [0, SIDE], 100) <= 1);
    }

    /// The light can also change all over the picture, but not in each area in another way.
    #[test]
    fn light_comes_back() {
        let original = plane(|_| 100);
        let brighter = kept(&original, |x, _| 98.0 - x as f32 / 64.0, 10.0);
        assert!(largest_error(&brighter, [0, SIDE], 100) <= 1);
    }

    /// An area that has become darker, like a thing that was mixed with something else.
    #[test]
    fn visible_changes_come_back() {
        let original = plane(|_| 100);
        let is_inside = |place: usize| (40..80).contains(&place);
        for (change, step, error) in [
            (8.0, 10.0, 1),
            (3.0, 10.0, 1),
            (3.0, 60.0, 3),
            (90.0, 60.0, 4),
        ] {
            let darker = |x, y| match is_inside(x) && is_inside(y) {
                true => 100.0 - change,
                false => 100.0,
            };
            let found = largest_error(&kept(&original, darker, step), [40, 80], 100);
            assert!(
                found <= error,
                "{found} after a change by {change}, step {step}"
            );
        }
        // Samples next to such an area do not get too large.
        let white = plane(|_| 255);
        let darker = |_, y| if y < 60 { 255.0 } else { 200.0 };
        let brighter = kept(&white, darker, 10.0);
        assert!(brighter.iter().all(|&sample| sample > 190));
    }

    /// Small pictures have less than one of the largest areas.
    #[test]
    fn any_size() {
        for (width, height) in [(8, 8), (16, 8), (8, 40), (72, 24)] {
            let original = vec![50; width * height];
            let cleaned = vec![45 * PRECISION; width * height];
            let kept = keep_differences(&original, &cleaned, width, 4.0);
            assert!(kept.iter().all(|&sample| sample >= 49), "{width}x{height}");
        }
    }
}
