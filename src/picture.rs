//! The picture being decoded.

use std::sync::Arc;

use crate::deblock;
use crate::frame::Frame;
use crate::pps::Pps;
use crate::slice::SliceHeader;
use crate::sps::Sps;

/// What later macroblocks and the deblocking filter need to know about a
/// decoded macroblock.
#[derive(Debug, Clone)]
pub(crate) struct Macroblock {
    /// Index into [`Picture::slices`], or `None` until it has been decoded.
    pub slice: Option<u32>,
    /// `QPY` as the deblocking filter sees it, which is 0 for I_PCM.
    pub qp: u8,
    /// `TotalCoeff` of each 4x4 block: 16 luma in raster order, 4 Cb, 4 Cr.
    pub total_coeff: [u8; 24],
    /// `Intra4x4PredMode` in raster order; 2 (DC) in other macroblock types.
    pub intra_4x4_modes: [u8; 16],
}

/// What the deblocking filter needs to know about a slice.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SliceInfo {
    pub disable_deblocking_filter_idc: u8,
    pub filter_offsets: [i8; 2],
    pub chroma_qp_index_offset: [i8; 2],
}

/// Sample value of missing macroblocks.
const GREY: u8 = 128;

pub(crate) struct Picture {
    pub sps: Arc<Sps>,
    /// Header of the first slice, to tell when the next picture starts.
    pub first_header: SliceHeader,
    pub width_in_mbs: usize,
    pub planes: [Vec<u8>; 3],
    pub macroblocks: Vec<Macroblock>,
    pub slices: Vec<SliceInfo>,
}

impl Picture {
    pub fn new(sps: Arc<Sps>, first_header: SliceHeader) -> Picture {
        let width_in_mbs = sps.pic_width_in_mbs as usize;
        let count = width_in_mbs * sps.frame_height_in_mbs() as usize;
        let plane = |mb_size: usize| vec![GREY; count * mb_size];
        let empty = Macroblock {
            slice: None,
            qp: 0,
            total_coeff: [0; 24],
            intra_4x4_modes: [2; 16],
        };
        Picture {
            sps,
            first_header,
            width_in_mbs,
            planes: [plane(256), plane(64), plane(64)],
            macroblocks: vec![empty; count],
            slices: Vec::new(),
        }
    }

    /// Registers a slice and returns its number.
    pub fn add_slice(&mut self, header: &SliceHeader, pps: &Pps) -> u32 {
        self.slices.push(SliceInfo {
            disable_deblocking_filter_idc: header.disable_deblocking_filter_idc,
            filter_offsets: header.filter_offsets,
            chroma_qp_index_offset: pps.chroma_qp_index_offset,
        });
        self.slices.len() as u32 - 1
    }

    /// Distance between the rows of a plane.
    pub fn stride(&self, plane: usize) -> usize {
        self.width_in_mbs * if plane == 0 { 16 } else { 8 }
    }

    /// Index of a macroblock's first sample in a plane, and the stride.
    pub fn origin(&self, address: usize, plane: usize) -> (usize, usize) {
        let size = if plane == 0 { 16 } else { 8 };
        let stride = self.stride(plane);
        let (x, y) = (address % self.width_in_mbs, address / self.width_in_mbs);
        (y * size * stride + x * size, stride)
    }

    /// Makes a macroblock look like one that was never decoded.
    pub fn blank(&mut self, address: usize) {
        for plane in 0..3 {
            let size = if plane == 0 { 16 } else { 8 };
            let (at, stride) = self.origin(address, plane);
            for y in 0..size {
                self.planes[plane][at + y * stride..][..size].fill(GREY);
            }
        }
    }

    /// Deblocks the picture and turns it into a frame.
    pub fn finish(mut self) -> Frame {
        deblock::deblock(&mut self);
        let coded_width = self.width_in_mbs * 16;
        Frame {
            coded_width,
            coded_height: self.planes[0].len() / coded_width,
            crop: self.sps.crop,
            missing_macroblocks: self
                .macroblocks
                .iter()
                .filter(|mb| mb.slice.is_none())
                .count(),
            planes: self.planes,
        }
    }
}
