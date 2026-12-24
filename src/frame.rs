use std::fmt;
use std::sync::Arc;

use crate::sample::Sample;
use crate::shared::SharedPicture;
use crate::sps::Crop;

/// A decoded frame: 4:2:0 planes in the order Y, Cb, Cr. Cb and Cr of
/// black-and-white video are medium grey everywhere, which is 128 for 8 bits.
///
/// Samples have 8 bits in most video, and up to 10 in the High 10 profile.
/// [`Frame::to_i420`] always gives 8 bits. To get all of them, use
/// [`Frame::rows`] for 8-bit frames and [`Frame::rows_16`] for others.
#[derive(Clone)]
pub struct Frame {
    /// Also used by the decoder, as a reference picture.
    pub(crate) picture: Arc<SharedPicture>,
    pub(crate) crop: Crop,
    pub(crate) timestamp: Option<i64>,
}

impl PartialEq for Frame {
    fn eq(&self, other: &Frame) -> bool {
        (self.width(), self.height()) == (other.width(), other.height())
            && self.timestamp == other.timestamp
            && self.picture.bit_depths == other.picture.bit_depths
            && self.picture.outcome() == other.picture.outcome()
            && (0..3).all(|plane| match self.is_eight_bit() {
                true => self.samples::<u8>(plane).eq(other.samples(plane)),
                false => self.samples::<u16>(plane).eq(other.samples(plane)),
            })
    }
}

impl Eq for Frame {}

impl fmt::Debug for Frame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Frame")
            .field("width", &self.width())
            .field("height", &self.height())
            .field("bit_depth", &self.bit_depth(0))
            .field("missing_macroblocks", &self.missing_macroblocks())
            .field("is_damaged", &self.is_damaged())
            .finish_non_exhaustive()
    }
}

impl Frame {
    /// Width of the visible picture in luma samples.
    pub fn width(&self) -> usize {
        self.picture.width - (self.crop.left + self.crop.right) as usize
    }

    /// Height of the visible picture in luma samples.
    pub fn height(&self) -> usize {
        self.picture.height - (self.crop.top + self.crop.bottom) as usize
    }

    /// What was given to [`Decoder::decode_sample`](crate::Decoder::decode_sample)
    /// or [`Decoder::set_timestamp`](crate::Decoder::set_timestamp) for this
    /// frame.
    pub fn timestamp(&self) -> Option<i64> {
        self.timestamp
    }

    /// Width and height of a plane: 0 for Y, 1 for Cb, 2 for Cr.
    pub fn plane_size(&self, plane: usize) -> (usize, usize) {
        match plane {
            0 => (self.width(), self.height()),
            // Cropping is in steps of two luma samples, so both are even.
            _ => (self.width() / 2, self.height() / 2),
        }
    }

    /// Bits per sample of a plane: 8, 9 or 10. Luma and chroma can differ.
    pub fn bit_depth(&self, plane: usize) -> u8 {
        self.picture.bit_depths.of_plane(plane)
    }

    fn is_eight_bit(&self) -> bool {
        self.picture.bit_depths.is_eight()
    }

    /// The visible rows of a plane, from top to bottom, if all planes have
    /// 8 bits per sample.
    pub fn rows(&self, plane: usize) -> Option<impl Iterator<Item = &[u8]>> {
        self.is_eight_bit().then(|| self.samples(plane))
    }

    /// The visible rows of a plane, from top to bottom, if any plane has more
    /// than 8 bits per sample. Values go up to 2^[`Frame::bit_depth`] - 1.
    pub fn rows_16(&self, plane: usize) -> Option<impl Iterator<Item = &[u16]>> {
        (!self.is_eight_bit()).then(|| self.samples(plane))
    }

    fn samples<S: Sample>(&self, plane: usize) -> impl Iterator<Item = &[S]> {
        let (width, height) = self.plane_size(plane);
        let shift = usize::from(plane != 0);
        let left = self.crop.left as usize >> shift;
        let top = self.crop.top as usize >> shift;
        (top..top + height).map(move |y| &self.picture.samples(plane, y)[left..left + width])
    }

    /// Number of macroblocks that were lost or damaged. They are filled in
    /// from other frames or from what is around them.
    ///
    /// When an interlaced frame has only one field, the other one counts as
    /// missing. Its lines are those of the field that is there.
    pub fn missing_macroblocks(&self) -> usize {
        self.picture.outcome().missing_macroblocks
    }

    /// Whether parts of the frame may look wrong, because macroblocks are
    /// missing here or in a frame that this one was predicted from.
    pub fn is_damaged(&self) -> bool {
        self.picture.outcome().is_damaged()
    }

    /// The visible picture as planar I420 bytes without padding. Samples with
    /// more than 8 bits are rounded.
    pub fn to_i420(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.width() * self.height() * 3 / 2);
        for plane in 0..3 {
            if self.is_eight_bit() {
                self.samples(plane)
                    .for_each(|row| out.extend_from_slice(row));
                continue;
            }
            let extra = self.bit_depth(plane) - 8;
            let half = (1 << extra) >> 1;
            let round = |sample: &u16| ((sample + half) >> extra).min(255) as u8;
            self.samples(plane)
                .for_each(|row| out.extend(row.iter().map(round)));
        }
        out
    }

    /// The visible picture as planar I420 without padding, with the bit depth
    /// it was coded with.
    pub fn to_i420_16(&self) -> Vec<u16> {
        let mut out = Vec::with_capacity(self.width() * self.height() * 3 / 2);
        for plane in 0..3 {
            if self.is_eight_bit() {
                self.samples::<u8>(plane)
                    .for_each(|row| out.extend(row.iter().map(|&s| u16::from(s))));
            } else {
                self.samples(plane)
                    .for_each(|row| out.extend_from_slice(row));
            }
        }
        out
    }
}
