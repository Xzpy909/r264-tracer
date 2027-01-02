//! The picture as decoders will have it, which others are predicted from.

use std::sync::Arc;

use super::interpolated::{Filler, Margins};
use super::row::RowCoder;
use super::write::SliceWriter;
use crate::deblock::deblock_rows;
use crate::picture::{Macroblock, Picture};
use crate::recovery::Damage;
use crate::sample::Planes;
use crate::shared::{Outcome, Publisher, SharedPicture};

/// Where a picture goes that others are predicted from. If this goes away early, they get a
/// grey one, so that no thread waits for it forever.
pub(super) struct Output {
    samples: Filler,
    publisher: Publisher,
}

impl Output {
    pub fn new(margins: Arc<Margins>, shared: Arc<SharedPicture>) -> Output {
        Output {
            samples: Filler::new(margins),
            publisher: Publisher::new(shared, Damage::NONE),
        }
    }
}

/// Completes one row after the other, and lets other threads read from it as soon as
/// possible.
pub(super) struct Finisher {
    /// The last row, and the one above it.
    picture: Picture,
    /// How many rows there are so far, and in the end.
    rows: usize,
    height: usize,
    samples: Filler,
    /// Those that are not published yet.
    macroblocks: Vec<Macroblock>,
    publisher: Publisher,
}

impl Finisher {
    /// `two_rows` has room for two rows of the picture, which has `height` of them, and knows
    /// its slice.
    pub fn new(two_rows: Picture, height: usize, output: Output) -> Finisher {
        Finisher {
            picture: two_rows,
            rows: 0,
            height,
            samples: output.samples,
            macroblocks: Vec::new(),
            publisher: output.publisher,
        }
    }

    /// Adds the row that has just been coded.
    pub fn add(&mut self, coder: &RowCoder, writer: &SliceWriter) {
        let width = self.picture.width_in_mbs;
        // Nothing here needs those above the last row any more. At first there are none.
        let above = self.picture.macroblocks.drain(..width);
        match self.rows {
            0 | 1 => drop(above),
            _ => self.macroblocks.extend(above),
        }
        (self.picture.macroblocks).extend_from_slice(writer.row());
        let Planes::Eight(planes) = &mut self.picture.planes else {
            unreachable!("the encoder only makes 8-bit pictures");
        };
        for (plane, samples) in planes.iter_mut().enumerate() {
            let middle = samples.len() / 2;
            let (above, below) = samples.split_at_mut(middle);
            above.copy_from_slice(below);
            below.copy_from_slice(coder.row(plane));
        }
        deblock_rows(&mut self.picture, 1);
        self.rows += 1;

        // The next row still changes the last three lines of luma and the last one of chroma,
        // which comes in pairs of lines here.
        let Planes::Eight(planes) = &self.picture.planes else {
            return;
        };
        let (is_first, is_last) = (self.rows == 1, self.rows == self.height);
        self.samples.add([0, 1, 2].map(|plane| {
            let (lines, open) = if plane == 0 { (16, 3) } else { (8, 2) };
            let start = if is_first { lines } else { lines - open };
            let end = if is_last { 2 * lines } else { 2 * lines - open };
            let stride = self.picture.stride(plane);
            &planes[plane][start * stride..end * stride]
        }));
        if is_last {
            let start = if is_first { width } else { 0 };
            let last = self.picture.macroblocks.drain(start..);
            self.macroblocks.extend(last);
        }
        self.publisher.publish_macroblocks(&mut self.macroblocks);
    }

    /// After all rows.
    pub fn finish(self) {
        self.publisher.finish(Outcome {
            missing_macroblocks: 0,
            damage: Damage::NONE,
        });
    }
}
