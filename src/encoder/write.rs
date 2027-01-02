//! Writes the macroblocks of a picture, for which all decisions are made.

use super::row::{Input, can_be_too_large};
use super::syntax::{Coded, Entropy, MacroblockWriter, follow_qp};
use crate::neighbours::Neighbours;
use crate::picture::{Kind, Macroblock, Picture};

/// The most bits that a macroblock may have (clause A.3.1), with some room for the
/// end of the slice. An I_PCM macroblock has less.
const MAX_BITS: usize = 3200 - 16;

/// Writes one macroblock after the other.
pub(super) struct SliceWriter<'a> {
    input: &'a Input,
    entropy: Entropy,
    /// The current row, and above it the one before. Its planes are not used.
    picture: Picture,
    row: usize,
    /// See [`MacroblockWriter::last_qp`].
    last_qp: i8,
    last_qp_changed: bool,
}

impl<'a> SliceWriter<'a> {
    /// `entropy` continues after the header of the slice, which tells the quantizer `qp`.
    pub fn new(input: &'a Input, entropy: Entropy, qp: u8) -> SliceWriter<'a> {
        SliceWriter {
            picture: input.two_rows(),
            input,
            entropy,
            row: 0,
            last_qp: qp as i8,
            last_qp_changed: false,
        }
    }

    /// Goes to the start of a row, which has to be the next one.
    pub fn start_row(&mut self, row: usize) {
        self.row = row;
        if row > 0 {
            let width = self.picture.width_in_mbs;
            let (above, below) = self.picture.macroblocks.split_at_mut(width);
            above.swap_with_slice(below);
        }
    }

    /// The macroblocks of the current row as the decoder will have them.
    pub fn row(&self) -> &[Macroblock] {
        &self.picture.macroblocks[self.picture.width_in_mbs..]
    }

    /// Writes the next macroblock of the row. If that would take more bits than the standard
    /// allows, this returns `false` and leaves everything as it was. Then it has to be I_PCM.
    #[must_use]
    pub fn add(&mut self, x: usize, coded: &Coded) -> bool {
        let address = self.picture.width_in_mbs + x;
        let slice_type = self.input.context.slice_type;
        let mut mb = coded.macroblock.clone();
        let mut last_qp = self.last_qp;
        follow_qp(&mut mb, &mut last_qp);
        // With CAVLC, a single level can be impossible.
        let is_certain = self.input.common.headers.has_cabac && !can_be_too_large(coded);
        let mark = (!is_certain).then(|| self.entropy.mark());
        let bits_before = self.entropy.bit_count();
        let mut writer = MacroblockWriter {
            entropy: &mut self.entropy,
            picture: &self.picture,
            neighbours: &Neighbours::new(&self.picture, 0, address, false),
            slice_type,
            has_8x8: self.input.has_8x8(),
            references: [0, 1].map(|list| self.input.references[list].len()),
            last_qp: self.last_qp,
            last_qp_changed: self.last_qp_changed,
        };
        writer.skip_flag(mb.kind == Kind::Skipped);
        match mb.kind {
            Kind::Skipped => (),
            Kind::Pcm => {
                writer.pcm();
                self.pcm_samples(x);
            }
            _ => {
                writer.macroblock(&mut mb, coded);
                if let Some(mark) = mark {
                    let bits = self.entropy.bit_count() - bits_before;
                    if self.entropy.is_impossible() || bits > MAX_BITS {
                        self.entropy.go_back(mark);
                        return false;
                    }
                }
            }
        }
        self.last_qp_changed = last_qp != self.last_qp;
        self.last_qp = last_qp;
        self.picture.macroblocks[address] = mb;
        let is_last =
            x + 1 == self.picture.width_in_mbs && self.row + 1 == self.input.common.size.1;
        self.entropy.end_of_macroblock(is_last);
        true
    }

    /// Writes the samples of an I_PCM macroblock.
    fn pcm_samples(&mut self, x: usize) {
        for (plane, source) in self.input.source.iter().enumerate() {
            let (width, height) = self.picture.format.macroblock_size(plane);
            let stride = self.picture.stride(plane);
            let rows = source[self.row * height * stride..].chunks_exact(stride);
            let rows = rows.take(height).map(|row| &row[x * width..][..width]);
            // The encoder starts anew each time, but nothing comes in between.
            self.entropy.pcm_samples(rows);
        }
    }

    /// The bytes of the slice after all rows.
    pub fn finish(self) -> Vec<u8> {
        self.entropy.finish()
    }
}
