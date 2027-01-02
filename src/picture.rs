//! The picture being decoded.

use std::sync::Arc;

use crate::conceal;
use crate::deblock;
use crate::dpb::{OrderCount, Reference};
use crate::inter::MotionVector;
use crate::pps::Pps;
use crate::recovery::{Damage, Trust};
use crate::sample::{Format, Planes, grey, with_planes};
use crate::sei::{PictureTiming, SeiMessage};
use crate::shared::{Outcome, Publisher, SharedPicture};
use crate::slice::SliceHeader;
use crate::sps::Sps;

/// The kinds of macroblocks that are told apart after decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Intra4x4,
    Intra8x8,
    Intra16x16,
    Pcm,
    /// The macroblock type of SI slices, which is predicted like Intra_4x4.
    Switching,
    /// Any inter macroblock besides the following.
    Inter,
    /// B_Direct_16x16.
    Direct,
    /// P_Skip and B_Skip.
    Skipped,
    /// I_BL: predicted from the intra macroblocks of a lower layer (SVC).
    IntraBase,
}

/// What later macroblocks and the deblocking filter need to know about a
/// decoded macroblock.
#[derive(Debug, Clone)]
pub(crate) struct Macroblock {
    /// Index into [`Picture::slices`], or `None` until it has been decoded.
    pub slice: Option<u32>,
    /// Whether it is a field macroblock in a frame: one of a pair in which
    /// each macroblock has the lines of one field.
    pub is_field: bool,
    pub kind: Kind,
    /// Whether it is in an SP or SI slice.
    pub is_switching: bool,
    /// `QPY` as the deblocking filter sees it, which is 0 for I_PCM.
    pub qp: i8,
    /// `TotalCoeff` of each 4x4 block in raster order: 16 of Y, then 16 each
    /// for Cb and Cr, of which 4:2:0 uses the first 4 and 4:2:2 the first 8.
    /// With CABAC, the parts of an 8x8 block all have the count of the whole.
    pub total_coeff: [u8; 48],
    /// `transform_size_8x8_flag`.
    pub transform_8x8: bool,
    /// `Intra4x4PredMode` or `Intra8x8PredMode` for each 4x4 block in raster
    /// order; 2 (DC) in other macroblock types.
    pub intra_modes: [u8; 16],
    pub intra_chroma_mode: u8,
    /// `CodedBlockPatternLuma`, and `CodedBlockPatternChroma` from bit 4.
    pub coded_block_pattern: u8,
    /// Whether the DC blocks of Intra_16x16 luma, Cb and Cr have levels, from
    /// bit 0. In 4:4:4, all of them are of Intra_16x16.
    pub coded_dc: u8,
    /// For each list the reference index of each 8x8 block, or -1 if it does
    /// not use the list.
    pub ref_idx: [[i8; 4]; 2],
    /// The pictures these indices stand for.
    pub ref_ids: [[u32; 4]; 2],
    /// For each list the motion vector of each 4x4 block in raster order.
    pub vectors: [[MotionVector; 16]; 2],
    /// Whether all blocks have the same reference pictures and vectors.
    pub is_uniform: bool,
    /// Magnitudes of the vector differences they were coded as, up to 255.
    pub vector_differences: [[[u8; 2]; 16]; 2],
    /// Mask of the 8x8 blocks that use direct prediction.
    pub direct_blocks: u8,
    /// Masks of those whose reference index is taken from a lower layer, for
    /// each list.
    pub inherited_blocks: [u8; 2],
    /// `base_mode_flag`. Until a layer is complete, these are of kind
    /// [`Kind::Inter`].
    pub base_mode: bool,
    /// Whether its levels were in a data partition that is lost.
    pub has_lost_levels: bool,
}

impl Macroblock {
    /// A macroblock without residual, prediction modes or motion.
    pub fn new(slice: Option<u32>) -> Macroblock {
        Macroblock {
            slice,
            is_field: false,
            kind: Kind::Inter,
            is_switching: false,
            qp: 0,
            total_coeff: [0; 48],
            transform_8x8: false,
            intra_modes: [2; 16],
            intra_chroma_mode: 0,
            coded_block_pattern: 0,
            coded_dc: 0,
            ref_idx: [[-1; 4]; 2],
            ref_ids: [[0; 4]; 2],
            vectors: [[MotionVector::default(); 16]; 2],
            is_uniform: false,
            vector_differences: [[[0; 2]; 16]; 2],
            direct_blocks: 0,
            inherited_blocks: [0; 2],
            base_mode: false,
            has_lost_levels: false,
        }
    }

    pub fn is_intra(&self) -> bool {
        matches!(
            self.kind,
            Kind::Intra4x4
                | Kind::Intra8x8
                | Kind::Intra16x16
                | Kind::Pcm
                | Kind::Switching
                | Kind::IntraBase
        )
    }
}

/// What the deblocking filter needs to know about a slice.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SliceInfo {
    pub disable_deblocking_filter_idc: u8,
    pub filter_offsets: [i8; 2],
    pub chroma_qp_index_offset: [i8; 2],
    /// Whether an error cut it short.
    pub is_damaged: bool,
}

/// A frame, or a field that is coded on its own.
pub(crate) struct Picture {
    pub sps: Arc<Sps>,
    /// Header of the first slice, to tell when the next picture starts.
    pub first_header: SliceHeader,
    pub order_count: OrderCount,
    /// For the user.
    pub timestamp: Option<i64>,
    pub timing: Option<PictureTiming>,
    pub messages: Vec<SeiMessage>,
    pub trust: Trust,
    pub width_in_mbs: usize,
    /// Whether macroblocks come in pairs, one above the other, that can be
    /// field or frame macroblocks (`MbaffFrameFlag`).
    pub has_pairs: bool,
    pub format: Format,
    pub planes: Planes,
    /// In rows. The macroblocks of a pair have the same places whether they are
    /// field macroblocks, the top field first, or frame macroblocks.
    pub macroblocks: Vec<Macroblock>,
    pub slices: Vec<SliceInfo>,
    /// The macroblocks that later pictures get to see, if they are not the same.
    /// Those of SVC streams have the motion of the lowest layer.
    pub motion: Option<Vec<Macroblock>>,
    /// Of the missing pictures that others stood in for in prediction.
    pub damage: Damage,
    /// See [`Picture::take_layer`].
    incomplete_macroblocks: usize,
    /// The pictures it was predicted from.
    used: Vec<Arc<SharedPicture>>,
    publisher: Publisher,
    /// Number of macroblock rows that went through the deblocking filter.
    deblocked_rows: usize,
    /// How many macroblocks from the start are decoded, in decoding order.
    /// `None` if rows are not to be published before the end.
    complete_to: Option<usize>,
    /// Where the next slice starts, counted the same way. Macroblocks from there on that are decoded
    /// already do not count, because the slice will replace them.
    slice_limit: usize,
}

impl Picture {
    pub fn new(
        sps: Arc<Sps>,
        first_header: SliceHeader,
        (order_count, trust): (OrderCount, Trust),
        in_chunks: bool,
    ) -> Picture {
        let width_in_mbs = sps.pic_width_in_mbs as usize;
        let is_field = first_header.field_pic_flag;
        let height_in_mbs = sps.frame_height_in_mbs() as usize >> usize::from(is_field);
        let count = width_in_mbs * height_in_mbs;
        let format = sps.format();
        let has_fields = !sps.frame_mbs_only_flag && !is_field;
        let has_pairs = sps.mb_adaptive_frame_field_flag && !is_field;
        let size = (width_in_mbs * 16, height_in_mbs * 16);
        let shared = SharedPicture::new(size, format, in_chunks, has_fields);
        Picture {
            sps,
            first_header,
            order_count,
            timestamp: None,
            timing: None,
            messages: Vec::new(),
            trust,
            width_in_mbs,
            has_pairs,
            format,
            planes: Planes::grey(count * 256, format),
            macroblocks: vec![Macroblock::new(None); count],
            slices: Vec::new(),
            motion: None,
            incomplete_macroblocks: 0,
            damage: Damage::NONE,
            used: Vec::new(),
            publisher: Publisher::new(Arc::new(shared), Damage::within(trust.number)),
            deblocked_rows: 0,
            complete_to: None,
            slice_limit: 0,
        }
    }

    /// Registers a slice and returns its number.
    pub fn add_slice(&mut self, header: &SliceHeader, pps: &Pps) -> u32 {
        self.slices.push(SliceInfo {
            disable_deblocking_filter_idc: header.disable_deblocking_filter_idc,
            filter_offsets: header.filter_offsets,
            chroma_qp_index_offset: pps.chroma_qp_index_offset,
            is_damaged: false,
        });
        self.slices.len() as u32 - 1
    }

    /// Takes note that an error cut the latest slice short.
    pub fn mark_damaged_slice(&mut self) {
        if let Some(slice) = self.slices.last_mut() {
            slice.is_damaged = true;
        }
    }

    /// Whether a redundant slice is of use, because the slice it is a copy of
    /// is lost or damaged.
    pub fn needs_copy(&self, header: &SliceHeader) -> bool {
        let start = self.start_of(header);
        if start >= self.macroblocks.len() {
            return false;
        }
        match self.macroblocks[self.address(start)].slice {
            Some(slice) => self.slices[slice as usize].is_damaged,
            None => true,
        }
    }

    /// How many macroblocks come before a slice in decoding order.
    pub fn start_of(&self, header: &SliceHeader) -> usize {
        let step = 1 + usize::from(self.has_pairs);
        (header.first_mb_in_slice as usize).saturating_mul(step)
    }

    /// The address of a macroblock, which tells its place, from its number in
    /// decoding order.
    pub fn address(&self, number: usize) -> usize {
        if !self.has_pairs {
            return number;
        }
        let (pair, width) = (number / 2, self.width_in_mbs);
        (pair / width * 2 + number % 2) * width + pair % width
    }

    /// The reverse of [`Picture::address`].
    pub fn number(&self, address: usize) -> usize {
        if !self.has_pairs {
            return address;
        }
        let (x, y) = (address % self.width_in_mbs, address / self.width_in_mbs);
        (y / 2 * self.width_in_mbs + x) * 2 + y % 2
    }

    /// Takes back macroblocks of an earlier slice from the one with a certain
    /// number on, where another slice starts. The earlier one was damaged and
    /// went on after its end.
    pub fn make_room(&mut self, number: usize) {
        if number >= self.macroblocks.len() {
            return;
        }
        let slice = self.macroblocks[self.address(number)].slice;
        if slice.is_some() {
            for number in number..self.macroblocks.len() {
                let address = self.address(number);
                if self.macroblocks[address].slice == slice {
                    self.macroblocks[address] = Macroblock::new(None);
                }
            }
        }
    }

    /// Distance between the rows of a plane.
    pub fn stride(&self, plane: usize) -> usize {
        self.width_in_mbs * self.format.macroblock_size(plane).0
    }

    /// Index of the first sample of a macroblock in a plane, and the distance
    /// between its rows.
    pub fn lines_of(&self, address: usize, plane: usize) -> (usize, usize) {
        let (at, stride) = self.origin(address, plane);
        if !self.macroblocks[address].is_field {
            return (at, stride);
        }
        let (_, height) = self.format.macroblock_size(plane);
        // The bottom field starts one line below the top field.
        let is_bottom = address / self.width_in_mbs % 2 == 1;
        let back = if is_bottom { (height - 1) * stride } else { 0 };
        (at - back, 2 * stride)
    }

    /// Index of the first sample in a plane at the place of a macroblock, and
    /// the stride. For field macroblocks see [`Picture::lines_of`].
    pub fn origin(&self, address: usize, plane: usize) -> (usize, usize) {
        let (width, height) = self.format.macroblock_size(plane);
        let stride = self.stride(plane);
        let (x, y) = (address % self.width_in_mbs, address / self.width_in_mbs);
        (y * height * stride + x * width, stride)
    }

    /// Makes a macroblock look like one that was never decoded.
    pub fn blank(&mut self, address: usize) {
        for plane in 0..3 {
            let (width, height) = self.format.macroblock_size(plane);
            let (at, stride) = self.lines_of(address, plane);
            let grey = grey(self.format.depth(plane));
            with_planes!(&mut self.planes, planes => {
                for y in 0..height {
                    planes[plane][at + y * stride..][..width].fill(grey as _);
                }
            });
        }
    }

    /// Takes note of what the lost data partitions of the latest slice do to it. Intra
    /// macroblocks are of no use without their levels, but others still have their motion.
    pub fn give_up_lost_levels(&mut self) {
        let slice = self.slices.len() as u32 - 1;
        let mut has_losses = false;
        for address in 0..self.macroblocks.len() {
            let mb = &self.macroblocks[address];
            if mb.slice != Some(slice) || !mb.has_lost_levels {
                continue;
            }
            has_losses = true;
            if mb.is_intra() {
                let is_field = mb.is_field;
                self.blank(address);
                self.macroblocks[address] = Macroblock {
                    is_field,
                    ..Macroblock::new(None)
                };
            }
        }
        if has_losses {
            self.mark_damaged_slice();
            self.mark_damaged();
        }
    }

    /// What other pictures and the user get to see.
    pub fn shared(&self) -> Arc<SharedPicture> {
        self.publisher.picture().clone()
    }

    /// Remembers that the picture is predicted from this one.
    pub fn use_reference(&mut self, reference: &Reference) {
        self.damage.add(reference.damage);
        let picture = &reference.view.picture;
        if !self.used.iter().any(|used| Arc::ptr_eq(used, picture)) {
            self.used.push(picture.clone());
        }
    }

    /// Makes rows available to other pictures as soon as they are finished.
    /// The slices have to come in order for that.
    pub fn publish_early(&mut self) {
        self.complete_to = Some(0);
    }

    /// Prepares for a slice that starts at the macroblock with the number
    /// `first`. `next` is that of the slice after it.
    pub fn start_slice(&mut self, first: usize, next: Option<usize>) {
        self.slice_limit = next.unwrap_or(self.macroblocks.len());
        // After a loss, the rest has to wait for concealment.
        self.complete_to = self.complete_to.filter(|&end| first <= end).map(|_| first);
    }

    /// Takes over the contents of a picture that went through the deblocking filter
    /// already. `incomplete_macroblocks` have only been decoded in part.
    pub fn take_layer(&mut self, layer: Picture, incomplete_macroblocks: usize) {
        self.inherit_damage(&layer);
        self.planes = layer.planes;
        self.macroblocks = layer.macroblocks;
        self.slices = layer.slices;
        self.incomplete_macroblocks = incomplete_macroblocks;
        self.deblocked_rows = self.macroblocks.len() / self.width_in_mbs;
    }

    /// Counts the damage of another picture, and of those it was predicted from, for
    /// this one as well.
    pub fn inherit_damage(&mut self, other: &Picture) {
        self.damage.add(other.damage);
        self.used.extend(other.used.iter().cloned());
    }

    /// Takes note that something in the picture is lost.
    pub fn mark_damaged(&mut self) {
        self.damage.add(Damage::within(self.trust.number));
    }

    /// The damage of the picture and of those it was predicted from.
    pub fn whole_damage(&self) -> Damage {
        let mut damage = self.damage;
        for picture in &self.used {
            damage.add(picture.outcome().damage);
        }
        self.trust.judge(damage, !self.used.is_empty())
    }

    /// Takes note that the current slice is decoded up to the macroblock with a
    /// certain number, and publishes rows that are finished.
    pub fn advance(&mut self, number: usize) {
        let Some(complete_to) = &mut self.complete_to else {
            return;
        };
        *complete_to = number;
        // Pairs are complete two rows at a time.
        let step = 1 + usize::from(self.has_pairs);
        let rows = number.min(self.slice_limit) / (self.width_in_mbs * step) * step;
        // Intra prediction needs the samples of the last row as they were
        // before deblocking.
        if self.deblocked_rows + 2 * step > rows {
            return;
        }
        while self.deblocked_rows + 2 * step <= rows {
            self.deblock_next_row();
        }
        // The next row still changes the last lines, three in each field.
        let lines = self.deblocked_rows * 16 - 3 * step;
        self.publisher
            .publish(&self.planes, &self.macroblocks, lines);
    }

    /// Puts the next row, or the next two if there are pairs, through the deblocking filter.
    /// Nothing can be predicted from its samples as they were before.
    pub fn deblock_next_row(&mut self) {
        deblock::deblock_rows(self, self.deblocked_rows);
        self.deblocked_rows += 1 + usize::from(self.has_pairs);
    }

    /// Does what is left when all slices are decoded. `references` are the
    /// pictures that can be used for concealment.
    pub fn finish(mut self, references: &[Reference]) {
        let missing = self.macroblocks.iter().filter(|mb| mb.slice.is_none());
        let missing_macroblocks = missing.count() + self.incomplete_macroblocks;
        if missing_macroblocks > 0 {
            self.mark_damaged();
        }
        let rows = self.macroblocks.len() / self.width_in_mbs;
        while self.deblocked_rows < rows {
            self.deblock_next_row();
        }
        conceal::conceal(&mut self, references);
        let planes = std::mem::replace(&mut self.planes, Planes::Eight(Default::default()));
        let motion = self.motion.take();
        let macroblocks = motion.unwrap_or_else(|| std::mem::take(&mut self.macroblocks));
        self.publisher.publish_rest(planes, macroblocks);
        let damage = self.whole_damage();
        self.publisher.finish(Outcome {
            missing_macroblocks,
            damage,
        });
    }
}
