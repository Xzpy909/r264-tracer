//! Which macroblocks lie around another one (clause 6.4.9 to 6.4.12).

use crate::picture::{Macroblock, Picture};

/// The neighbouring macroblocks that belong to the same slice, by address.
#[derive(Clone, Copy)]
pub(crate) struct Neighbours {
    pub left: Option<Left>,
    pub above: Option<usize>,
    pub above_right: Option<usize>,
    /// With the line of luma samples in it that is above the current one.
    pub above_left: Option<(usize, usize)>,
}

/// The macroblocks on the left.
#[derive(Clone, Copy)]
pub(crate) enum Left {
    /// One that has the same lines as the current macroblock.
    One(usize),
    /// Two field macroblocks beside a frame macroblock, whose lines take turns.
    /// The current macroblock starts at this line of the pair.
    Fields([usize; 2], usize),
    /// Two frame macroblocks beside a field macroblock, which has every second
    /// line from this one on.
    Frames([usize; 2], usize),
}

impl Left {
    /// The macroblock on the left of a line of luma samples, and the line in
    /// that macroblock (Table 6-4).
    #[inline]
    pub fn at(self, line: usize) -> (usize, usize) {
        match self {
            Left::One(address) => (address, line),
            Left::Fields(pair, start) => {
                let line = start + line;
                (pair[line % 2], line / 2)
            }
            Left::Frames(pair, start) => {
                let line = start + 2 * line;
                (pair[line / 16], line % 16)
            }
        }
    }
}

impl Neighbours {
    /// Those of the macroblock at `address`, which is going to be a field
    /// macroblock in a frame if `is_field` is set.
    pub fn new(picture: &Picture, slice: u32, address: usize, is_field: bool) -> Neighbours {
        Neighbours::with(picture, address, is_field, |other| {
            picture.macroblocks[other].slice == Some(slice)
        })
    }

    /// The same with another test for whether a macroblock belongs to the slice.
    #[inline]
    pub fn with(
        picture: &Picture,
        address: usize,
        is_field: bool,
        belongs: impl Fn(usize) -> bool,
    ) -> Neighbours {
        let width = picture.width_in_mbs;
        let x = address % width;
        let find = |inside: bool, address: usize, distance: usize| {
            let other = address.checked_sub(distance).filter(|_| inside)?;
            belongs(other).then_some(other)
        };
        if !picture.has_pairs {
            return Neighbours {
                left: find(x > 0, address, 1).map(Left::One),
                above: find(true, address, width),
                above_right: find(x + 1 < width, address, width - 1),
                above_left: find(x > 0, address, width + 1).map(|other| (other, 15)),
            };
        }

        let is_bottom = address / width % 2 == 1;
        let top = if is_bottom { address - width } else { address };
        let half = usize::from(is_bottom);
        let is_field_pair = |address: usize| picture.macroblocks[address].is_field;
        // The macroblock with the samples above the pair, given the address of
        // the lower one there: from the same field, or else the lowest line.
        let above = |bottom: Option<usize>| {
            bottom.map(
                |bottom| match is_field && !is_bottom && is_field_pair(bottom) {
                    true => bottom - width,
                    false => bottom,
                },
            )
        };
        let left_pair = find(x > 0, top, 1).map(|left| [left, left + width]);
        let left = left_pair.map(|pair| match (is_field, is_field_pair(pair[0])) {
            (false, true) => Left::Fields(pair, 16 * half),
            (true, false) => Left::Frames(pair, half),
            _ => Left::One(pair[half]),
        });
        if is_bottom && !is_field {
            return Neighbours {
                left,
                above: find(true, address, width),
                above_right: None,
                above_left: left_pair.map(|pair| match is_field_pair(pair[0]) {
                    true => (pair[1], 7),
                    false => (pair[0], 15),
                }),
            };
        }
        Neighbours {
            left,
            above: above(find(true, top, width)),
            above_right: above(find(x + 1 < width, top, width - 1)),
            above_left: above(find(x > 0, top, width + 1)).map(|other| (other, 15)),
        }
    }
}

/// Which samples around a macroblock intra prediction can use.
#[derive(Clone, Copy)]
pub(crate) struct Usable {
    /// The upper and the lower half on the left.
    pub left: [bool; 2],
    /// The last sample beside the upper half.
    pub left_middle: bool,
    pub above: bool,
    pub above_right: bool,
    pub above_left: bool,
}

impl Usable {
    /// `test` tells whether a macroblock can be used.
    pub fn new(neighbours: &Neighbours, test: impl Fn(usize) -> bool) -> Usable {
        let left = |lines: [usize; 2]| match neighbours.left {
            Some(left) => lines.iter().all(|&line| test(left.at(line).0)),
            None => false,
        };
        Usable {
            // Two lines are enough to find both fields.
            left: [left([0, 7]), left([8, 15])],
            left_middle: left([7; 2]),
            above: neighbours.above.is_some_and(&test),
            above_right: neighbours.above_right.is_some_and(&test),
            above_left: neighbours.above_left.is_some_and(|(other, _)| test(other)),
        }
    }
}

/// Values from the blocks to the left of and above a block.
pub(crate) struct Beside<T> {
    pub left: Option<T>,
    pub above: Option<T>,
}

#[cfg(feature = "unstable-encoder")]
impl<T> Beside<T> {
    pub fn map<U>(self, change: impl Fn(T) -> U) -> Beside<U> {
        Beside {
            left: self.left.map(&change),
            above: self.above.map(&change),
        }
    }
}

impl Neighbours {
    /// Looks up `value` beside a block. `block` is the raster position among
    /// the `width` by `height` blocks that make up the macroblock `current`.
    #[inline]
    pub fn beside<T>(
        &self,
        picture: &Picture,
        current: &Macroblock,
        block: usize,
        (width, height): (usize, usize),
        value: impl Fn(&Macroblock, usize) -> T,
    ) -> Beside<T> {
        // In luma samples.
        let block_height = 16 / height;
        Beside {
            left: if block % width > 0 {
                Some(value(current, block - 1))
            } else {
                self.left.map(|left| {
                    let (address, line) = left.at(block / width * block_height);
                    let block = line / block_height * width + width - 1;
                    value(&picture.macroblocks[address], block)
                })
            },
            above: if block >= width {
                Some(value(current, block - width))
            } else {
                self.above.map(|above| {
                    let block = block + width * (height - 1);
                    value(&picture.macroblocks[above], block)
                })
            },
        }
    }

    /// The same for whole macroblocks.
    pub fn macroblocks_beside<'a>(&self, picture: &'a Picture) -> Beside<&'a Macroblock> {
        let other = |address: usize| &picture.macroblocks[address];
        Beside {
            left: self.left.map(|left| other(left.at(0).0)),
            above: self.above.map(other),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks lines against the picture: whichever way the pairs are coded,
    /// neighbouring samples are in the same line of it.
    #[test]
    fn lines_on_the_left_are_at_the_same_height() {
        // The height of a line within a pair.
        let height = |is_field: bool, half: usize, line: usize| match is_field {
            true => 2 * line + half,
            false => 16 * half + line,
        };
        for half in [0, 1] {
            for line in 0..16 {
                let (other, there) = Left::Fields([0, 1], 16 * half).at(line);
                assert_eq!(height(true, other, there), height(false, half, line));
                let (other, there) = Left::Frames([0, 1], half).at(line);
                assert_eq!(height(false, other, there), height(true, half, line));
            }
        }
    }
}
