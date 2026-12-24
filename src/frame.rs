use std::sync::Arc;

use crate::sps::Crop;

/// Samples of the coded picture, before cropping: Y, Cb, Cr.
pub(crate) type Planes = [Vec<u8>; 3];

/// A decoded frame: 8-bit 4:2:0 planes in the order Y, Cb, Cr. Cb and Cr of
/// black-and-white video are 128 everywhere.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    /// Shared with the reference pictures.
    pub(crate) planes: Arc<Planes>,
    pub(crate) coded_width: usize,
    pub(crate) coded_height: usize,
    pub(crate) crop: Crop,
    pub(crate) missing_macroblocks: usize,
    pub(crate) uses_damaged_reference: bool,
}

impl Frame {
    /// Width of the visible picture in luma samples.
    pub fn width(&self) -> usize {
        self.coded_width - (self.crop.left + self.crop.right) as usize
    }

    /// Height of the visible picture in luma samples.
    pub fn height(&self) -> usize {
        self.coded_height - (self.crop.top + self.crop.bottom) as usize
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
        self.planes[plane]
            .chunks_exact(self.coded_width >> shift)
            .skip(self.crop.top as usize >> shift)
            .take(height)
            .map(move |row| &row[left..left + width])
    }

    /// Number of macroblocks that were lost or damaged. They are filled in
    /// from other frames or from what is around them.
    pub fn missing_macroblocks(&self) -> usize {
        self.missing_macroblocks
    }

    /// Whether parts of the frame may look wrong, because macroblocks are
    /// missing here or in a frame that this one was predicted from.
    pub fn is_damaged(&self) -> bool {
        self.missing_macroblocks > 0 || self.uses_damaged_reference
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
