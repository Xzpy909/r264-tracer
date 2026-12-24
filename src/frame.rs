use std::fmt;
use std::sync::Arc;

use crate::shared::SharedPicture;
use crate::sps::Crop;

/// A decoded frame: 8-bit 4:2:0 planes in the order Y, Cb, Cr. Cb and Cr of
/// black-and-white video are 128 everywhere.
#[derive(Clone)]
pub struct Frame {
    /// Also used by the decoder, as a reference picture.
    pub(crate) picture: Arc<SharedPicture>,
    pub(crate) crop: Crop,
}

impl PartialEq for Frame {
    fn eq(&self, other: &Frame) -> bool {
        (self.width(), self.height()) == (other.width(), other.height())
            && self.picture.outcome() == other.picture.outcome()
            && (0..3).all(|plane| self.rows(plane).eq(other.rows(plane)))
    }
}

impl Eq for Frame {}

impl fmt::Debug for Frame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Frame")
            .field("width", &self.width())
            .field("height", &self.height())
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

    /// Width and height of a plane: 0 for Y, 1 for Cb, 2 for Cr.
    pub fn plane_size(&self, plane: usize) -> (usize, usize) {
        match plane {
            0 => (self.width(), self.height()),
            // Cropping is in steps of two luma samples, so both are even.
            _ => (self.width() / 2, self.height() / 2),
        }
    }

    /// The visible rows of a plane, from top to bottom.
    pub fn rows(&self, plane: usize) -> impl Iterator<Item = &[u8]> {
        let (width, height) = self.plane_size(plane);
        let shift = usize::from(plane != 0);
        let left = self.crop.left as usize >> shift;
        let top = self.crop.top as usize >> shift;
        (top..top + height).map(move |y| &self.picture.samples(plane, y)[left..left + width])
    }

    /// Number of macroblocks that were lost or damaged. They are filled in
    /// from other frames or from what is around them.
    pub fn missing_macroblocks(&self) -> usize {
        self.picture.outcome().missing_macroblocks
    }

    /// Whether parts of the frame may look wrong, because macroblocks are
    /// missing here or in a frame that this one was predicted from.
    pub fn is_damaged(&self) -> bool {
        self.picture.outcome().is_damaged()
    }

    /// The visible picture as planar I420 bytes without padding.
    pub fn to_i420(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.width() * self.height() * 3 / 2);
        for plane in 0..3 {
            for row in self.rows(plane) {
                out.extend_from_slice(row);
            }
        }
        out
    }
}
