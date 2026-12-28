//! What the macroblocks of a slice need to know about it.

use std::sync::Arc;

use crate::dpb::{OrderCount, Reference, distance_scale};
use crate::error::{Error, Result};
use crate::inter::Weights;
use crate::pps::Pps;
use crate::scaling::LevelScale;
use crate::slice::{PredWeightTable, SliceHeader, SliceType};
use crate::sps::Sps;
use crate::switching::Switching;
use crate::transform::Scan;

/// Reference lists 0 and 1. Entries without a picture are `None`.
pub(crate) type ReferenceLists = [Vec<Option<Reference>>; 2];

#[derive(Clone)]
pub(crate) struct SliceContext {
    /// SP slices count as P and SI slices as I.
    pub slice_type: SliceType,
    /// For those two.
    pub switching: Option<Switching>,
    /// Empty for lists that the slice type does not have.
    pub references: ReferenceLists,
    /// Picture order count of the current picture, or of the field that a field
    /// macroblock belongs to.
    pub poc: i32,
    /// Which field of the frame that is, or `None` for a whole frame.
    pub parity: Option<usize>,
    pub scan: &'static Scan,
    pub direct_spatial: bool,
    pub direct_8x8_inference: bool,
    pub chroma_qp_index_offset: [i8; 2],
    pub constrained_intra_pred: bool,
    /// Whether there is chroma that is coded in its own way, as in 4:2:0 and
    /// 4:2:2.
    pub has_chroma: bool,
    /// Whether Cb and Cr are coded in the same way as luma, in 4:4:4.
    pub is_444: bool,
    pub transform_8x8_mode: bool,
    /// Whether macroblocks with the lowest quantizer are lossless.
    pub allows_lossless: bool,
    pub level_scale: Arc<LevelScale>,
    weighting: Weighting,
}

/// How the predictions from the lists are weighted (clause 8.4.2.3).
#[derive(Clone)]
enum Weighting {
    Default,
    Explicit(Arc<PredWeightTable>),
    Implicit,
}

impl SliceContext {
    pub fn new(
        sps: &Sps,
        pps: &Pps,
        header: &SliceHeader,
        references: ReferenceLists,
        order_count: OrderCount,
    ) -> SliceContext {
        let weighting = match &header.pred_weight_table {
            Some(table) => Weighting::Explicit(Arc::new(table.clone())),
            None if header.slice_type == SliceType::B && pps.weighted_bipred_idc == 2 => {
                Weighting::Implicit
            }
            None => Weighting::Default,
        };
        let (slice_type, is_switch) = match header.slice_type {
            SliceType::Sp => (SliceType::P, Some(header.sp_for_switch_flag)),
            SliceType::Si => (SliceType::I, Some(true)),
            slice_type => (slice_type, None),
        };
        // Planes that are coded on their own have the scaling lists of 4:4:4.
        let mut level_scale = LevelScale::new(
            sps.scaling_matrix.as_ref(),
            pps.scaling_matrix.as_ref(),
            sps.chroma_format_idc == 3,
        );
        if sps.separate_colour_plane_flag {
            level_scale.select_plane(header.colour_plane_id.into());
        }
        SliceContext {
            slice_type,
            switching: is_switch.map(|is_switch| Switching {
                qs: header.slice_qs,
                is_switch,
            }),
            references,
            poc: order_count.frame(),
            parity: header.parity(),
            scan: Scan::new(header.field_pic_flag),
            direct_spatial: header.direct_spatial_mv_pred_flag,
            direct_8x8_inference: sps.direct_8x8_inference_flag,
            chroma_qp_index_offset: pps.chroma_qp_index_offset,
            constrained_intra_pred: pps.constrained_intra_pred_flag,
            has_chroma: matches!(sps.chroma_array_type(), 1 | 2),
            is_444: sps.chroma_array_type() == 3,
            transform_8x8_mode: pps.transform_8x8_mode_flag,
            allows_lossless: sps.qpprime_y_zero_transform_bypass_flag,
            level_scale: Arc::new(level_scale),
            weighting,
        }
    }

    /// What changes for field macroblocks in a frame. Their references are the
    /// fields of those of the slice: first the one of the same parity, then the
    /// other one (clause 8.4.2.1).
    pub fn for_fields(&self, order_count: OrderCount) -> [SliceContext; 2] {
        [0, 1].map(|parity| {
            let fields_of = |reference: &Option<Reference>| {
                [parity, 1 - parity].map(|parity| reference.as_ref().map(|r| r.field(parity)))
            };
            let mut context = self.clone();
            context.references = [0, 1].map(|list: usize| {
                let frames = self.references[list].iter();
                frames.flat_map(fields_of).collect()
            });
            context.poc = order_count.field(parity);
            context.parity = Some(parity);
            context.scan = Scan::new(true);
            if let Weighting::Explicit(table) = &mut context.weighting {
                // Both fields have the weights of the frame.
                let table = Arc::make_mut(table);
                for list in &mut table.weights {
                    *list = list.iter().flat_map(|weights| [*weights; 2]).collect();
                }
            }
            context
        })
    }

    /// Whether it is an SI slice, which has one more macroblock type.
    pub fn has_switching_type(&self) -> bool {
        self.slice_type == SliceType::I && self.switching.is_some()
    }

    pub fn is_b(&self) -> bool {
        self.slice_type == SliceType::B
    }

    pub fn reference(&self, list: usize, index: usize) -> Result<&Reference> {
        self.references[list]
            .get(index)
            .and_then(|r| r.as_ref())
            .ok_or(Error::Invalid("missing reference picture"))
    }

    /// The weights for the reference indices of a partition in both lists,
    /// which are -1 for unused lists. `None` stands for a plain average.
    pub fn weights(&self, indices: [i8; 2]) -> Option<Weights> {
        match &self.weighting {
            Weighting::Default => None,
            Weighting::Explicit(table) => {
                let mut weights = Weights {
                    log2_denominators: [
                        table.luma_log2_weight_denom,
                        table.chroma_log2_weight_denom,
                    ],
                    ..Weights::default()
                };
                for (list, index) in indices.into_iter().enumerate() {
                    if let Ok(index) = usize::try_from(index) {
                        weights.factors[list] = table.weights[list][index];
                    }
                }
                Some(weights)
            }
            Weighting::Implicit => {
                let [Ok(first), Ok(second)] = indices.map(usize::try_from) else {
                    return None;
                };
                let first = self.reference(0, first).ok()?;
                let second = self.reference(1, second).ok()?;
                if second.is_long_term {
                    return None;
                }
                let weight = (distance_scale(self.poc, first, second)? >> 2) as i16;
                // 32 to 32 is a plain average.
                if weight == 32 || !(-64..=128).contains(&weight) {
                    return None;
                }
                Some(Weights {
                    log2_denominators: [5; 2],
                    factors: [[(64 - weight, 0); 3], [(weight, 0); 3]],
                })
            }
        }
    }
}
