//! Writes the macroblocks of a picture, for which all decisions are made.

use std::sync::Arc;

use super::row::{Input, Row};
use super::syntax::{Coded, Entropy, MacroblockWriter, follow_qp};
use crate::neighbours::Neighbours;
use crate::picture::{Kind, Picture};
use crate::slice::SliceType;

/// The most bits that a macroblock may have (clause A.3.1), with some room for the
/// end of the slice. An I_PCM macroblock has less.
const MAX_BITS: usize = 3200 - 16;

/// Writes one row after the other.
pub(super) struct SliceWriter {
    input: Arc<Input>,
    entropy: Entropy,
    /// The last row, and above it the one before. Its planes are not used.
    picture: Picture,
    /// How many rows there are so far.
    rows: usize,
    /// See [`MacroblockWriter::last_qp`].
    last_qp: i8,
    last_qp_changed: bool,
    /// The macroblocks that have too many bits.
    too_large: Vec<usize>,
}

impl SliceWriter {
    /// `entropy` continues after the header of the slice, which tells the quantizer `qp`.
    pub fn new(input: Arc<Input>, entropy: Entropy, qp: u8) -> SliceWriter {
        SliceWriter {
            picture: input.two_rows(),
            input,
            entropy,
            rows: 0,
            last_qp: qp as i8,
            last_qp_changed: false,
            too_large: Vec::new(),
        }
    }

    pub fn add(&mut self, row: &Row) {
        let width = self.picture.width_in_mbs;
        let (above, below) = self.picture.macroblocks.split_at_mut(width);
        above.swap_with_slice(below);
        for (x, coded) in row.coded.iter().enumerate() {
            self.macroblock(x, coded);
            let is_last = x + 1 == width && self.rows + 1 == self.input.rows;
            self.entropy.end_of_macroblock(is_last);
        }
        self.rows += 1;
    }

    fn macroblock(&mut self, x: usize, coded: &Coded) {
        let address = self.picture.width_in_mbs + x;
        let slice_type = self.input.context.slice_type;
        let mut mb = coded.macroblock.clone();
        let last_qp = self.last_qp;
        follow_qp(&mut mb, &mut self.last_qp);
        let bits_before = self.entropy.bit_count();
        let mut writer = MacroblockWriter {
            entropy: &mut self.entropy,
            picture: &self.picture,
            neighbours: &Neighbours::new(&self.picture, 0, address, false),
            slice_type,
            has_8x8: self.input.has_8x8,
            references: [0, 1].map(|list| self.input.references[list].len()),
            last_qp,
            last_qp_changed: self.last_qp_changed,
        };
        if slice_type != SliceType::I {
            writer.skip_flag(mb.kind == Kind::Skipped);
        }
        match mb.kind {
            Kind::Skipped => (),
            Kind::Pcm => {
                writer.pcm();
                self.pcm_samples(x);
            }
            _ => {
                writer.macroblock(&mut mb, coded);
                let bits = self.entropy.bit_count() - bits_before;
                if self.entropy.is_impossible() || bits > MAX_BITS {
                    self.too_large
                        .push(self.rows * self.picture.width_in_mbs + x);
                }
            }
        }
        self.last_qp_changed = self.last_qp != last_qp;
        self.picture.macroblocks[address] = mb;
    }

    /// Writes the samples of an I_PCM macroblock.
    fn pcm_samples(&mut self, x: usize) {
        for (plane, source) in self.input.source.iter().enumerate() {
            let (width, height) = self.picture.format.macroblock_size(plane);
            let stride = self.picture.stride(plane);
            let rows = source[self.rows * height * stride..].chunks_exact(stride);
            let rows = rows.take(height).map(|row| &row[x * width..][..width]);
            // The encoder starts anew each time, but nothing comes in between.
            self.entropy.pcm_samples(rows);
        }
    }

    /// The bytes of the slice after all rows. If some macroblocks have more bits than the
    /// standard allows, this tells which ones instead. They have to be I_PCM.
    pub fn finish(self) -> Result<Vec<u8>, Vec<usize>> {
        match self.too_large.is_empty() {
            true => Ok(self.entropy.finish()),
            false => Err(self.too_large),
        }
    }
}
