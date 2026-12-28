//! Where a layer lies over the one it is predicted from (clause G.6).

use super::header::{InterLayer, LayerSlice, Offsets};
use crate::error::{Error, Result};
use crate::picture::Picture;
use crate::slice::SliceHeader;
use crate::sps::Sps;

/// The size of a picture and how its lines are coded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Shape {
    /// In luma samples. The height is that of the picture, which can be a field.
    pub width: i32,
    pub height: i32,
    /// `field_pic_flag`
    pub is_field: bool,
    /// Whether that is the bottom field.
    pub is_bottom: bool,
    /// `MbaffFrameFlag`
    pub has_pairs: bool,
    /// `frame_mbs_only_flag`
    pub is_progressive: bool,
}

impl Shape {
    pub fn new(sps: &Sps, header: &SliceHeader) -> Shape {
        let is_field = header.field_pic_flag;
        Shape {
            width: sps.pic_width_in_mbs as i32 * 16,
            height: (sps.frame_height_in_mbs() as i32 * 16) >> i32::from(is_field),
            is_field,
            is_bottom: header.bottom_field_flag,
            has_pairs: sps.mb_adaptive_frame_field_flag && !is_field,
            is_progressive: sps.frame_mbs_only_flag,
        }
    }

    pub fn of(picture: &Picture) -> Shape {
        Shape::new(&picture.sps, &picture.first_header)
    }
}

/// How a layer lies over the one it is predicted from.
#[derive(Debug, Clone)]
pub(crate) struct Relation {
    pub current: Shape,
    pub below: Shape,
    /// The area of the current picture that the lower one covers, in luma
    /// samples: `ScaledRefLayerLeftOffset` and so on.
    pub left: i32,
    pub top: i32,
    pub width: i32,
    pub height: i32,
    /// Whether samples and motion have to be resampled
    /// (`SpatialResolutionChangeFlag`).
    pub is_resampled: bool,
    /// Whether that is for a picture of the same size or twice the size whose
    /// macroblocks fit together (`RestrictedSpatialResolutionChangeFlag`).
    pub is_simple: bool,
    pub inter_layer: InterLayer,
    pub area: Area,
    /// See [`LayerSlice::chroma_phase`].
    pub chroma_phase: [u8; 2],
    pub level_idc: u8,
}

impl Relation {
    /// `None` if the slice is not predicted from another layer. It is an error if
    /// the lower layer would have to shrink.
    pub fn new(
        slice: &LayerSlice,
        sps: &Sps,
        header: &SliceHeader,
        below: Shape,
    ) -> Result<Option<Relation>> {
        let Some(inter_layer) = slice.inter_layer.clone() else {
            return Ok(None);
        };
        let current = Shape::new(sps, header);
        let area = Area::new(inter_layer.offsets, sps);
        let ([left, top], [right, bottom]) = (area.start, area.end);
        let width = current.width - left - right;
        let field = i32::from(current.is_field);
        let height = current.height - (top + bottom) / (1 + field);
        // Frames of interlaced video can come from progressive ones of half the
        // height.
        let frame_height = |shape: Shape, height: i32| height * (1 + i32::from(shape.is_field));
        let doubling = 1 + i32::from(below.is_progressive && !current.is_progressive);
        if width < below.width
            || frame_height(current, height) < doubling * frame_height(below, below.height)
        {
            return Err(Error::Invalid("scaled_ref_layer_offset"));
        }
        let is_higher_quality = slice.header.quality_id > 0;
        let phase = slice.chroma_phase();
        let is_unchanged = !slice.has_own_offsets()
            && (width, height) == (below.width, below.height)
            && left % 16 == 0
            && top % (16 * (1 + field + i32::from(current.has_pairs))) == 0
            && current.is_field == below.is_field
            && current.has_pairs == below.has_pairs
            && phase == inter_layer.chroma_phase;
        let is_resampled = !is_higher_quality && !is_unchanged;
        let is_simple_size = |size: i32, below: i32| size == below || size == 2 * below;
        let is_simple = !is_resampled
            || (is_simple_size(width, below.width)
                && is_simple_size(height, below.height)
                && left % 16 == 0
                && top % (16 * (1 + field)) == 0
                && !current.has_pairs
                && !below.has_pairs
                && current.is_field == below.is_field);
        Ok(Some(Relation {
            current,
            below,
            left,
            top,
            width,
            height,
            is_resampled,
            is_simple,
            inter_layer,
            area,
            chroma_phase: phase,
            level_idc: sps.level_idc,
        }))
    }

    /// Whether the layers have the same size but do not start at the same place.
    pub fn is_shifted(&self) -> bool {
        !self.is_resampled
            && (self.left != 0
                || self.top != 0
                || self.width != self.current.width
                || self.height != self.current.height)
    }

    /// The place in the lower layer of a macroblock at the same or a shifted place,
    /// if it is there.
    pub fn shifted_address(&self, x: usize, y: usize) -> Option<usize> {
        let place = |at: usize, offset: i32, size: i32| {
            let at = at as i32 - offset / 16;
            (0..size / 16).contains(&at).then_some(at as usize)
        };
        let x = place(x, self.left, self.below.width)?;
        let y = place(
            y,
            self.top / (1 + i32::from(self.current.is_field)),
            self.below.height,
        )?;
        Some(y * (self.below.width / 16) as usize + x)
    }

    /// Whether a macroblock, or the pair that it belongs to, lies in the area
    /// that the lower layer covers (clause G.6.5). `x` and `y` count
    /// macroblocks.
    pub fn covers(&self, x: usize, y: usize) -> bool {
        let (x, y) = (x as i32, y as i32);
        let size = 16 * (1 + i32::from(self.current.is_field));
        let height = self.height * (1 + i32::from(self.current.is_field));
        let (first, last) = match self.current.has_pairs {
            true => (y / 2 * 2, y / 2 * 2 + 1),
            false => (y, y),
        };
        x >= (self.left + 15) / 16
            && x < (self.left + self.width) / 16
            && first >= (self.top + size - 1) / size
            && last < (self.top + height) / size
    }

    /// The place of the first luma sample of a macroblock in the picture, and the
    /// distance between its lines.
    pub fn corner(&self, address: usize, is_field: bool) -> (i32, i32, i32) {
        let width = self.current.width as usize / 16;
        let (x, y) = ((address % width) as i32, (address / width) as i32);
        match self.current.has_pairs && is_field {
            true => (16 * x, y / 2 * 32 + y % 2, 2),
            false => (16 * x, 16 * y, 1),
        }
    }

    /// Finds the macroblock of the lower layer at a luma sample of a macroblock
    /// (clause G.6.1). `is_field` is also set for those of field pictures.
    pub fn place(
        &self,
        below: &Picture,
        address: usize,
        is_field: bool,
        sample: (i32, i32),
    ) -> Place {
        let along = |at: i32, size: i32, below: i32| {
            let shift = self.shift(below);
            let (size, below) = (i64::from(size), i64::from(below));
            let scale = ((below << shift) + (size >> 1)) / size;
            let at = (i64::from(at) * scale + (1 << (shift - 1))) >> shift;
            at.clamp(0, below - 1) as usize
        };
        let (left, top, step) = self.corner(address, is_field);
        let x = left + sample.0 - self.left;
        let y = top + sample.1 * step - self.top / (1 + i32::from(self.current.is_field));
        let x = along(x, self.width, self.below.width);
        let y = along(y, self.height, self.below.height);

        let (column, row) = (x / 16, y / 16);
        let is_field_at =
            |row: usize| below.macroblocks[row * below.width_in_mbs + column].is_field;
        let (row, y) = if !self.current.has_pairs && !self.below.has_pairs {
            (row, y % 16)
        } else {
            match (is_field, is_field_at(row)) {
                (false, true) => {
                    // The top field, unless it is intra.
                    let first = row / 2 * 2;
                    let is_intra =
                        below.macroblocks[first * below.width_in_mbs + column].is_intra();
                    (first + usize::from(is_intra), row % 2 * 8 + y % 16 / 8 * 4)
                }
                (true, true) => {
                    let current_row = address / (self.current.width as usize / 16);
                    (row / 2 * 2 + current_row % 2, y % 32 / 2)
                }
                _ => (row, y % 16),
            }
        };
        Place {
            address: row * below.width_in_mbs + column,
            x: x % 16,
            y,
        }
    }

    /// The precision of a scale, given the size of the lower layer.
    pub fn shift(&self, size: i32) -> u32 {
        match self.level_idc {
            0..=30 => 16,
            _ => 31 - (size as u32).next_power_of_two().ilog2(),
        }
    }
}

/// How far the area predicted from a lower layer is from the sides of the frame,
/// in luma samples.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Area {
    /// From the left and from the top.
    pub start: [i32; 2],
    /// From the right and from the bottom.
    pub end: [i32; 2],
}

impl Area {
    pub fn new(offsets: Offsets, sps: &Sps) -> Area {
        let vertical = if sps.frame_mbs_only_flag { 2 } else { 4 };
        Area {
            start: [2 * offsets.left, vertical * offsets.top],
            end: [2 * offsets.right, vertical * offsets.bottom],
        }
    }
}

/// A luma sample of the lower layer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Place {
    /// The address of its macroblock.
    pub address: usize,
    /// Its place in there.
    pub x: usize,
    pub y: usize,
}
