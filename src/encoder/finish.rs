//! The picture as decoders will have it, which others are predicted from.

use std::sync::Arc;

use super::interpolated::{Chroma, Interpolated};
use super::row::Row;
use super::syntax::follow_qp;
use crate::picture::Picture;
use crate::sample::Planes;
use crate::shared::SharedPicture;

/// Completes one row after the other.
pub(super) struct Finisher {
    picture: Picture,
    /// How many rows there are so far.
    rows: usize,
    /// The quantizer of the last macroblock.
    last_qp: i8,
    /// Only for pictures that others are predicted from.
    margins: Option<Margins>,
}

/// The same samples with margins, and luma with those at half positions.
pub(super) struct Margins {
    pub luma: Interpolated,
    pub chroma: [Chroma; 2],
}

impl Finisher {
    /// `picture` has one slice, whose header tells the quantizer `qp`.
    pub fn new(picture: Picture, qp: u8, is_reference: bool) -> Finisher {
        let width = picture.width_in_mbs * 16;
        let height = picture.macroblocks.len() / picture.width_in_mbs * 16;
        let margins = || Margins {
            luma: Interpolated::empty(width, height),
            chroma: [(); 2].map(|()| Chroma::empty(width / 2, height / 2)),
        };
        Finisher {
            picture,
            rows: 0,
            last_qp: qp as i8,
            margins: is_reference.then(margins),
        }
    }

    pub fn add(&mut self, row: &Row) {
        let Planes::Eight(planes) = &mut self.picture.planes else {
            unreachable!("the encoder only makes 8-bit pictures");
        };
        for (plane, out) in planes.iter_mut().enumerate() {
            let samples = row.samples(plane);
            out[self.rows * samples.len()..][..samples.len()].copy_from_slice(samples);
        }
        let width = self.picture.width_in_mbs;
        let macroblocks = &mut self.picture.macroblocks[self.rows * width..][..width];
        for (out, coded) in macroblocks.iter_mut().zip(&row.coded) {
            *out = coded.macroblock.clone();
            follow_qp(out, &mut self.last_qp);
        }
        self.rows += 1;
        self.picture.deblock_next_row();

        let height = self.picture.macroblocks.len() / width;
        // The next row still changes the last three lines.
        let lines = match self.rows == height {
            true => height * 16,
            false => self.rows * 16 - 3,
        };
        if let (Some(margins), Planes::Eight(planes)) = (&mut self.margins, &self.picture.planes) {
            margins.luma.extend(&planes[0], lines);
            for (chroma, samples) in margins.chroma.iter_mut().zip(&planes[1..]) {
                chroma.extend(samples, lines / 2);
            }
        }
    }

    /// The whole picture after all rows.
    pub fn finish(self) -> (Arc<SharedPicture>, Option<Margins>) {
        let shared = self.picture.shared();
        self.picture.finish(&[]);
        (shared, self.margins)
    }
}
