//! Writing the syntax elements of macroblocks (clause 7.3.5; binarization and
//! contexts from clause 9.3.2 and 9.3.3.1). This is the reverse of
//! [`crate::syntax`].

use super::cabac::CabacEncoder;
use crate::inter::MotionVector;
use crate::macroblock::{BLOCK_ORDER, Levels};
use crate::neighbours::Neighbours;
use crate::picture::{Kind, Macroblock, Picture};

/// A macroblock that is ready to be written.
pub(super) struct Coded<'a> {
    /// With the number of levels in each block, which have to fit to its
    /// `coded_block_pattern`.
    pub macroblock: &'a Macroblock,
    pub levels: &'a Levels,
    /// `Intra16x16PredMode`, for macroblocks of that kind.
    pub mode_16x16: u8,
    /// Of inter macroblocks.
    pub vector_difference: MotionVector,
}

/// Writes the macroblocks of a slice.
pub(super) struct MacroblockWriter<'a> {
    pub cabac: &'a mut CabacEncoder,
    pub picture: &'a Picture,
    pub neighbours: &'a Neighbours,
    /// Whether it is a P slice and not an I slice.
    pub is_p: bool,
}

impl MacroblockWriter<'_> {
    /// `mb_skip_flag`.
    pub fn skip_flag(&mut self, is_skipped: bool) {
        let increment =
            self.neighbours
                .macroblocks_beside(self.picture)
                .increment(false, 1, |mb| mb.kind != Kind::Skipped);
        self.cabac.decision(11 + increment, is_skipped);
    }

    /// The start of `macroblock_layer()` for an I_PCM macroblock. Its samples have
    /// to follow.
    pub fn pcm(&mut self) {
        self.intra_type(None);
    }

    /// `macroblock_layer()` for the other kinds.
    pub fn macroblock(&mut self, coded: &Coded) {
        let mb = coded.macroblock;
        match mb.kind {
            Kind::Intra4x4 => {
                self.intra_type(Some((0, mb)));
                for block in BLOCK_ORDER {
                    self.intra_4x4_mode(mb, block);
                }
                self.intra_chroma_mode(mb);
            }
            Kind::Intra16x16 => {
                self.intra_type(Some((coded.mode_16x16, mb)));
                self.intra_chroma_mode(mb);
            }
            Kind::Inter => {
                // mb_type P_L0_16x16. There is only one reference picture, so
                // ref_idx_l0 is left out.
                for context in [14, 15, 16] {
                    self.cabac.decision(context, false);
                }
                self.vector_difference(coded.vector_difference);
            }
            _ => unreachable!("the encoder does not choose these"),
        }
        if mb.kind != Kind::Intra16x16 {
            self.coded_block_pattern(mb);
        }
        if mb.coded_block_pattern != 0 || mb.kind == Kind::Intra16x16 {
            // mb_qp_delta is always 0.
            self.cabac.decision(60, false);
            self.residual(mb, coded.levels);
        }
    }

    /// `mb_type` of an intra macroblock, which includes the prediction mode and the
    /// pattern of Intra_16x16 macroblocks. `None` stands for I_PCM.
    fn intra_type(&mut self, mb: Option<(u8, &Macroblock)>) {
        let is_4x4 = mb.is_some_and(|(_, mb)| mb.kind == Kind::Intra4x4);
        // For the first bin, the luma pattern, the two bins of the chroma pattern
        // and those of the prediction mode.
        let contexts = if self.is_p {
            self.cabac.decision(14, true);
            [17, 18, 19, 19, 20, 20]
        } else {
            let increment =
                self.neighbours
                    .macroblocks_beside(self.picture)
                    .increment(false, 1, |mb| mb.kind != Kind::Intra4x4);
            [3 + increment, 6, 7, 8, 9, 10]
        };
        self.cabac.decision(contexts[0], !is_4x4);
        let Some((mode, mb)) = mb else {
            self.cabac.terminate(true);
            return;
        };
        if is_4x4 {
            return;
        }
        self.cabac.terminate(false);
        let chroma = mb.coded_block_pattern >> 4;
        self.cabac
            .decision(contexts[1], mb.coded_block_pattern & 15 != 0);
        self.cabac.decision(contexts[2], chroma > 0);
        if chroma > 0 {
            self.cabac.decision(contexts[3], chroma == 2);
        }
        self.cabac.decision(contexts[4], mode >> 1 == 1);
        self.cabac.decision(contexts[5], mode & 1 == 1);
    }

    /// `prev_intra4x4_pred_mode_flag` and `rem_intra4x4_pred_mode`.
    fn intra_4x4_mode(&mut self, mb: &Macroblock, block: usize) {
        let predicted = predicted_mode(self.picture, self.neighbours, mb, block);
        let mode = mb.intra_modes[block];
        self.cabac.decision(68, mode == predicted);
        if mode != predicted {
            let rest = mode - u8::from(mode > predicted);
            (0..3).for_each(|i| self.cabac.decision(69, rest >> i & 1 == 1));
        }
    }

    /// `intra_chroma_pred_mode`.
    fn intra_chroma_mode(&mut self, mb: &Macroblock) {
        let increment =
            self.neighbours
                .macroblocks_beside(self.picture)
                .increment(false, 1, |mb| mb.intra_chroma_mode != 0);
        let mode = mb.intra_chroma_mode;
        self.cabac.decision(64 + increment, mode > 0);
        for i in 1..=mode.min(2) {
            self.cabac.decision(67, mode > i);
        }
    }

    /// `mvd_l0` for the whole macroblock.
    fn vector_difference(&mut self, difference: MotionVector) {
        let beside = self
            .neighbours
            .macroblocks_beside(self.picture)
            .map(|mb| mb.vector_differences[0]);
        for (component, value) in [difference.x, difference.y].into_iter().enumerate() {
            // The blocks at the upper left corner of this macroblock.
            let left = beside.left.map_or(0, |blocks| blocks[3][component]);
            let above = beside.above.map_or(0, |blocks| blocks[12][component]);
            let increment = match u32::from(left) + u32::from(above) {
                0..3 => 0,
                3..33 => 1,
                _ => 2,
            };
            self.cabac
                .motion_vector_difference(40 + 7 * component, increment, value.into());
        }
    }

    /// `coded_block_pattern`.
    fn coded_block_pattern(&mut self, mb: &Macroblock) {
        for block in 0..4 {
            let increment = self
                .neighbours
                .beside(self.picture, mb, block, (2, 2), |mb, block| {
                    mb.coded_block_pattern >> block & 1 == 0
                })
                .increment(false, 2, |is_zero| is_zero);
            let bit = mb.coded_block_pattern >> block & 1 == 1;
            self.cabac.decision(73 + increment, bit);
        }
        let chroma = |mb: &Macroblock| mb.coded_block_pattern >> 4;
        let beside = self.neighbours.macroblocks_beside(self.picture);
        let first = 77 + beside.increment(false, 2, |mb| chroma(mb) != 0);
        let second = 81 + beside.increment(false, 2, |mb| chroma(mb) == 2);
        self.cabac.decision(first, chroma(mb) > 0);
        if chroma(mb) > 0 {
            self.cabac.decision(second, chroma(mb) == 2);
        }
    }

    /// `residual()`.
    fn residual(&mut self, mb: &Macroblock, levels: &Levels) {
        let has_dc = mb.kind == Kind::Intra16x16;
        if has_dc {
            self.dc_block(mb, 0, 0, &levels.luma_dc);
        }
        for (i, levels) in levels.luma.chunks_exact(16).enumerate() {
            if mb.coded_block_pattern >> (i / 4) & 1 == 0 {
                continue;
            }
            let (category, levels) = if has_dc {
                (1, &levels[..15])
            } else {
                (2, levels)
            };
            self.block(mb, category, 0, BLOCK_ORDER[i], levels);
        }
        if mb.coded_block_pattern >> 4 > 0 {
            for (component, levels) in levels.chroma_dc.iter().enumerate() {
                self.dc_block(mb, 3, 1 + component, &levels[..4]);
            }
        }
        if mb.coded_block_pattern >> 4 == 2 {
            for (component, blocks) in levels.chroma_ac.iter().enumerate() {
                for (block, levels) in blocks[..4].iter().enumerate() {
                    self.block(mb, 4, 1 + component, block, &levels[..15]);
                }
            }
        }
    }

    /// A DC block of a plane, for which there is a bit in `coded_dc`.
    fn dc_block(&mut self, mb: &Macroblock, category: usize, plane: usize, levels: &[i32]) {
        let increment =
            self.neighbours
                .macroblocks_beside(self.picture)
                .increment(mb.is_intra(), 2, |mb| mb.coded_dc >> plane & 1 == 1);
        self.cabac.residual_block(category, increment, levels);
    }

    /// Another block of a plane, given its raster position.
    fn block(
        &mut self,
        mb: &Macroblock,
        category: usize,
        plane: usize,
        block: usize,
        levels: &[i32],
    ) {
        let size = if plane == 0 { (4, 4) } else { (2, 2) };
        let increment = self
            .neighbours
            .beside(self.picture, mb, block, size, |mb, block| {
                mb.total_coeff[16 * plane + block] > 0
            })
            .increment(mb.is_intra(), 2, |has_levels| has_levels);
        self.cabac.residual_block(category, increment, levels);
    }
}

/// The Intra_4x4 mode that is the cheapest to code for a block (clause 8.3.1.1).
pub(super) fn predicted_mode(
    picture: &Picture,
    neighbours: &Neighbours,
    mb: &Macroblock,
    block: usize,
) -> u8 {
    let beside = neighbours.beside(picture, mb, block, (4, 4), |mb, block| {
        mb.intra_modes[block]
    });
    match (beside.left, beside.above) {
        (Some(left), Some(above)) => left.min(above),
        _ => 2,
    }
}
