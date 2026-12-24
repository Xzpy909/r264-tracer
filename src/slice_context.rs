//! What the macroblocks of a slice need to know about it.

use crate::dpb::{Reference, distance_scale};
use crate::error::{Error, Result};
use crate::inter::Weights;
use crate::pps::Pps;
use crate::scaling::LevelScale;
use crate::slice::{PredWeightTable, SliceHeader, SliceType};
use crate::sps::Sps;
use crate::transform::Scan;

/// Reference lists 0 and 1. Entries without a picture are `None`.
pub(crate) type ReferenceLists = [Vec<Option<Reference>>; 2];

pub(crate) struct SliceContext {
    pub slice_type: SliceType,
    /// Empty for lists that the slice type does not have.
    pub references: ReferenceLists,
    /// Picture order count of the current picture.
    pub poc: i32,
    /// Which field of the frame it is, or `None` for a whole frame.
    pub parity: Option<usize>,
    pub scan: &'static Scan,
    pub direct_spatial: bool,
    pub direct_8x8_inference: bool,
    pub chroma_qp_index_offset: [i8; 2],
    pub constrained_intra_pred: bool,
    /// Whether there is chroma at all.
    pub has_chroma: bool,
    pub transform_8x8_mode: bool,
    pub level_scale: LevelScale,
    weighting: Weighting,
}

/// How the predictions from the lists are weighted (clause 8.4.2.3).
enum Weighting {
    Default,
    Explicit(PredWeightTable),
    Implicit,
}

impl SliceContext {
    pub fn new(
        sps: &Sps,
        pps: &Pps,
        header: &SliceHeader,
        references: ReferenceLists,
        poc: i32,
    ) -> SliceContext {
        let weighting = match &header.pred_weight_table {
            Some(table) => Weighting::Explicit(table.clone()),
            None if header.slice_type == SliceType::B && pps.weighted_bipred_idc == 2 => {
                Weighting::Implicit
            }
            None => Weighting::Default,
        };
        SliceContext {
            slice_type: header.slice_type,
            references,
            poc,
            parity: header.parity(),
            scan: Scan::new(header.field_pic_flag),
            direct_spatial: header.direct_spatial_mv_pred_flag,
            direct_8x8_inference: sps.direct_8x8_inference_flag,
            chroma_qp_index_offset: pps.chroma_qp_index_offset,
            constrained_intra_pred: pps.constrained_intra_pred_flag,
            has_chroma: sps.chroma_array_type() != 0,
            transform_8x8_mode: pps.transform_8x8_mode_flag,
            level_scale: LevelScale::new(sps.scaling_matrix.as_ref(), pps.scaling_matrix.as_ref()),
            weighting,
        }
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
