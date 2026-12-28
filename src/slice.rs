//! Slice headers (clause 7.3.3).

use crate::bits::BitReader;
use crate::error::{Error, Result};
use crate::layers::{LayerSlice, LayerSps};
use crate::nal::{NalType, NalUnit, ViewHeader};
use crate::pps::{Pps, SliceGroupMap};
use crate::sps::{PicOrderCntType, Sps};

/// `slice_type` without the "all slices alike" variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliceType {
    P,
    B,
    I,
    Sp,
    Si,
}

/// A slice header.
#[derive(Debug, Clone, PartialEq, Eq)]
// Fields are named after the syntax elements.
pub struct SliceHeader {
    pub nal_ref_idc: u8,
    /// Whether the slice belongs to an IDR picture.
    pub idr: bool,
    /// What the NAL unit, or the prefix before it, says in MVC streams.
    pub view: Option<ViewHeader>,
    pub first_mb_in_slice: u32,
    pub slice_type: SliceType,
    pub pic_parameter_set_id: u8,
    pub colour_plane_id: u8,
    pub frame_num: u32,
    pub field_pic_flag: bool,
    pub bottom_field_flag: bool,
    pub idr_pic_id: u32,
    pub pic_order_cnt_lsb: u32,
    pub delta_pic_order_cnt_bottom: i32,
    pub delta_pic_order_cnt: [i32; 2],
    pub redundant_pic_cnt: u8,
    pub direct_spatial_mv_pred_flag: bool,
    /// Number of active references in list 0 and list 1.
    pub num_ref_idx_active: [u8; 2],
    /// Reference list modifications for list 0 and list 1, in order.
    pub ref_pic_list_modification: [Vec<ListModification>; 2],
    /// Explicit prediction weights, if the slice has them.
    pub pred_weight_table: Option<PredWeightTable>,
    pub dec_ref_pic_marking: RefPicMarking,
    pub cabac_init_idc: u8,
    /// `SliceQPY`.
    pub slice_qp: i8,
    pub sp_for_switch_flag: bool,
    /// `QSY`, for SP and SI slices.
    pub slice_qs: i8,
    pub disable_deblocking_filter_idc: u8,
    /// `FilterOffsetA` and `FilterOffsetB`.
    pub filter_offsets: [i8; 2],
    pub slice_group_change_cycle: u32,
}

/// One `modification_of_pic_nums_idc` command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListModification {
    /// Subtract `abs_diff_pic_num_minus1 + 1` from the predicted number.
    Subtract(u32),
    /// Add `abs_diff_pic_num_minus1 + 1` to the predicted number.
    Add(u32),
    LongTerm {
        long_term_pic_num: u32,
    },
    /// Subtract `abs_diff_view_idx_minus1 + 1` from the predicted index of a
    /// view.
    SubtractView(u32),
    /// Add `abs_diff_view_idx_minus1 + 1` to it.
    AddView(u32),
}

/// Weights and offsets for explicit weighted prediction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PredWeightTable {
    pub luma_log2_weight_denom: u8,
    pub chroma_log2_weight_denom: u8,
    /// For each list and reference: (weight, offset) for Y, Cb and Cr.
    pub weights: [Vec<[(i16, i8); 3]>; 2],
}

/// `dec_ref_pic_marking()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RefPicMarking {
    /// `nal_ref_idc` is 0, so the picture is not a reference.
    NotReference,
    Idr {
        no_output_of_prior_pics_flag: bool,
        long_term_reference_flag: bool,
    },
    SlidingWindow,
    /// Memory management control operations, in order.
    Adaptive(Vec<MarkingOperation>),
}

/// One `memory_management_control_operation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkingOperation {
    /// Operation 1.
    UnmarkShortTerm { difference_of_pic_nums: u32 },
    /// Operation 2.
    UnmarkLongTerm { long_term_pic_num: u32 },
    /// Operation 3.
    ShortTermToLongTerm {
        difference_of_pic_nums: u32,
        long_term_frame_idx: u32,
    },
    /// Operation 4: `None` means that there are no long-term references.
    SetMaxLongTermIndex(Option<u32>),
    /// Operation 5.
    UnmarkAll,
    /// Operation 6.
    CurrentToLongTerm { long_term_frame_idx: u32 },
}

impl SliceHeader {
    /// Reads only the picture parameter set id. The rest of the header can
    /// not be read without the parameter sets.
    pub fn peek_pps_id(rbsp: &[u8]) -> Result<u8> {
        let r = &mut BitReader::new(rbsp);
        r.ue()?;
        r.ue()?;
        Ok(r.ue_max(255, "pic_parameter_set_id")? as u8)
    }

    /// Parses the header of a slice NAL unit and returns it with a reader at
    /// the start of the slice data.
    pub fn parse<'a>(nal: &'a NalUnit, sps: &Sps, pps: &Pps) -> Result<(Self, BitReader<'a>)> {
        let (header, _, reader) = SliceHeader::parse_layer(nal, sps, pps, None)?;
        Ok((header, reader))
    }

    /// The same for a slice of a certain layer, whose header has more in it
    /// (clause G.7.3.3.4). If its `quality_id` is not 0, a part is missing that
    /// has to be taken from the layer with a `quality_id` of 0.
    pub(crate) fn parse_layer<'a>(
        nal: &'a NalUnit,
        sps: &Sps,
        pps: &Pps,
        layer: Option<&LayerSps>,
    ) -> Result<(Self, Option<LayerSlice>, BitReader<'a>)> {
        let mut layer = match (layer, nal.layer) {
            (Some(sps), Some(header)) => Some(LayerSlice::new(header, sps)),
            _ => None,
        };
        let is_refinement = layer.as_ref().is_some_and(|l| l.header.quality_id > 0);
        let mut reader = BitReader::new(&nal.rbsp);
        let r = &mut reader;
        // Pictures of other views can be predicted from the first one also when
        // they are IDR pictures.
        let is_other_view = nal.kind == NalType::ViewSlice;
        let idr = match (nal.view, &layer) {
            (_, Some(layer)) => layer.header.idr,
            (Some(view), _) if is_other_view => view.idr,
            _ => nal.kind == NalType::IdrSlice,
        };
        let nal_ref_idc = nal.ref_idc;
        if idr && nal_ref_idc == 0 {
            return Err(Error::Invalid("nal_ref_idc"));
        }

        let first_mb_in_slice = r.ue()?;
        let slice_type = match r.ue_max(9, "slice_type")? % 5 {
            0 => SliceType::P,
            1 => SliceType::B,
            2 => SliceType::I,
            3 => SliceType::Sp,
            _ => SliceType::Si,
        };
        if idr && !is_other_view && !matches!(slice_type, SliceType::I | SliceType::Si) {
            return Err(Error::Invalid("slice_type"));
        }
        let pic_parameter_set_id = r.ue_max(255, "pic_parameter_set_id")? as u8;
        let colour_plane_id = if sps.separate_colour_plane_flag {
            match r.bits(2)? {
                plane @ 0..3 => plane as u8,
                _ => return Err(Error::Invalid("colour_plane_id")),
            }
        } else {
            0
        };
        let frame_num = r.bits(sps.log2_max_frame_num.into())?;
        let field_pic_flag = !sps.frame_mbs_only_flag && r.flag()?;
        let bottom_field_flag = field_pic_flag && r.flag()?;
        let idr_pic_id = if idr {
            r.ue_max(65535, "idr_pic_id")?
        } else {
            0
        };

        let mut pic_order_cnt_lsb = 0;
        let mut delta_pic_order_cnt_bottom = 0;
        let mut delta_pic_order_cnt = [0; 2];
        let frame_has_bottom = pps.bottom_field_pic_order_in_frame_present_flag && !field_pic_flag;
        match sps.pic_order_cnt {
            PicOrderCntType::Lsb {
                log2_max_pic_order_cnt_lsb,
            } => {
                pic_order_cnt_lsb = r.bits(log2_max_pic_order_cnt_lsb.into())?;
                if frame_has_bottom {
                    delta_pic_order_cnt_bottom = r.se()?;
                }
            }
            PicOrderCntType::Cycle {
                delta_pic_order_always_zero_flag: false,
                ..
            } => {
                delta_pic_order_cnt[0] = r.se()?;
                if frame_has_bottom {
                    delta_pic_order_cnt[1] = r.se()?;
                }
            }
            _ => {}
        }
        let redundant_pic_cnt = if pps.redundant_pic_cnt_present_flag {
            r.ue_max(127, "redundant_pic_cnt")? as u8
        } else {
            0
        };

        let is_b = slice_type == SliceType::B;
        let is_p = matches!(slice_type, SliceType::P | SliceType::Sp);
        let has_lists = (is_p || is_b) && !is_refinement;
        let direct_spatial_mv_pred_flag = is_b && has_lists && r.flag()?;
        let mut num_ref_idx_active = [0; 2];
        if has_lists {
            let overridden = r.flag()?;
            let max = if field_pic_flag { 31 } else { 15 };
            for (list, active) in num_ref_idx_active[..=usize::from(is_b)]
                .iter_mut()
                .enumerate()
            {
                *active = if overridden {
                    1 + r.ue_max(max, "num_ref_idx_active_minus1")? as u8
                } else {
                    pps.num_ref_idx_default_active[list]
                };
                if u32::from(*active) > max + 1 {
                    return Err(Error::Invalid("num_ref_idx_active"));
                }
            }
        }

        let mut ref_pic_list_modification = [Vec::new(), Vec::new()];
        for list in 0..usize::from(has_lists) + usize::from(has_lists && is_b) {
            if r.flag()? {
                ref_pic_list_modification[list] =
                    parse_list_modification(r, num_ref_idx_active[list], is_other_view)?;
            }
        }
        let mut has_weights = has_lists
            && ((pps.weighted_pred_flag && is_p) || (pps.weighted_bipred_idc == 1 && is_b));
        if let (true, Some(layer)) = (has_weights, &mut layer) {
            layer.read_weight_flag(r)?;
            has_weights = !layer.base_pred_weight_table_flag;
        }
        let pred_weight_table = if has_weights {
            let lists = 1 + usize::from(is_b);
            let has_chroma = sps.chroma_array_type() != 0;
            Some(parse_weights(r, &num_ref_idx_active[..lists], has_chroma)?)
        } else {
            None
        };
        let dec_ref_pic_marking = if nal_ref_idc == 0 || is_refinement {
            RefPicMarking::NotReference
        } else {
            let marking = parse_marking(r, idr)?;
            if let Some(layer) = &mut layer {
                layer.read_base_marking(r)?;
            }
            marking
        };

        let cabac_init_idc = if pps.entropy_coding_mode_flag && (is_p || is_b) {
            r.ue_max(2, "cabac_init_idc")? as u8
        } else {
            0
        };
        let min_qp = -6 * (i32::from(sps.bit_depth_luma) - 8);
        let slice_qp = i32::from(pps.pic_init_qp).saturating_add(r.se()?);
        if slice_qp < min_qp || slice_qp > 51 {
            return Err(Error::Invalid("slice_qp_delta"));
        }
        let mut sp_for_switch_flag = false;
        let mut slice_qs = 0;
        if matches!(slice_type, SliceType::Sp | SliceType::Si) {
            sp_for_switch_flag = slice_type == SliceType::Sp && r.flag()?;
            slice_qs = i32::from(pps.pic_init_qs).saturating_add(r.se()?);
            if !(0..=51).contains(&slice_qs) {
                return Err(Error::Invalid("slice_qs_delta"));
            }
        }

        let mut disable_deblocking_filter_idc = 0;
        let mut filter_offsets = [0; 2];
        if pps.deblocking_filter_control_present_flag {
            disable_deblocking_filter_idc = r.ue_max(
                if layer.is_some() { 6 } else { 2 },
                "disable_deblocking_filter_idc",
            )? as u8;
            if disable_deblocking_filter_idc != 1 {
                filter_offsets = [
                    2 * r.se_range(-6, 6, "slice_alpha_c0_offset_div2")? as i8,
                    2 * r.se_range(-6, 6, "slice_beta_offset_div2")? as i8,
                ];
            }
        }
        let slice_group_change_cycle = match &pps.slice_groups {
            Some(groups) => match groups.map {
                SliceGroupMap::Changing { change_rate, .. } => {
                    // Ceil(Log2(PicSizeInMapUnits / SliceGroupChangeRate + 1)),
                    // where the division is exact.
                    let units = sps.pic_width_in_mbs * sps.pic_height_in_map_units;
                    let states = units.div_ceil(change_rate) + 1;
                    r.bits(u32::BITS - (states - 1).leading_zeros())?
                }
                _ => 0,
            },
            None => 0,
        };

        if let Some(layer) = &mut layer {
            layer.read(r)?;
        }

        let header = SliceHeader {
            nal_ref_idc,
            idr,
            view: nal.view,
            first_mb_in_slice,
            slice_type,
            pic_parameter_set_id,
            colour_plane_id,
            frame_num,
            field_pic_flag,
            bottom_field_flag,
            idr_pic_id,
            pic_order_cnt_lsb,
            delta_pic_order_cnt_bottom,
            delta_pic_order_cnt,
            redundant_pic_cnt,
            direct_spatial_mv_pred_flag,
            num_ref_idx_active,
            ref_pic_list_modification,
            pred_weight_table,
            dec_ref_pic_marking,
            cabac_init_idc,
            slice_qp: slice_qp as i8,
            sp_for_switch_flag,
            slice_qs: slice_qs as i8,
            disable_deblocking_filter_idc,
            filter_offsets,
            slice_group_change_cycle,
        };
        Ok((header, layer, reader))
    }

    /// Which field of the frame it is: 0 for the top field, 1 for the bottom
    /// field and `None` for the whole frame.
    pub(crate) fn parity(&self) -> Option<usize> {
        self.field_pic_flag
            .then_some(usize::from(self.bottom_field_flag))
    }

    /// Whether this slice and `other`, which comes later, belong to the same
    /// primary coded picture (clause 7.4.1.2.4). `other` can also be a redundant
    /// slice for that picture.
    pub fn same_picture(&self, other: &SliceHeader) -> bool {
        self.frame_num == other.frame_num
            && (self.pic_parameter_set_id == other.pic_parameter_set_id
                || other.redundant_pic_cnt > 0)
            && self.field_pic_flag == other.field_pic_flag
            && self.bottom_field_flag == other.bottom_field_flag
            && (self.nal_ref_idc == 0) == (other.nal_ref_idc == 0)
            && self.idr == other.idr
            && self.idr_pic_id == other.idr_pic_id
            && self.pic_order_cnt_lsb == other.pic_order_cnt_lsb
            && self.delta_pic_order_cnt_bottom == other.delta_pic_order_cnt_bottom
            && self.delta_pic_order_cnt == other.delta_pic_order_cnt
    }
}

fn parse_list_modification(
    r: &mut BitReader,
    active: u8,
    is_other_view: bool,
) -> Result<Vec<ListModification>> {
    let max = if is_other_view { 5 } else { 3 };
    let mut commands = Vec::new();
    loop {
        commands.push(match r.ue_max(max, "modification_of_pic_nums_idc")? {
            0 => ListModification::Subtract(r.ue()?.saturating_add(1)),
            1 => ListModification::Add(r.ue()?.saturating_add(1)),
            2 => ListModification::LongTerm {
                long_term_pic_num: r.ue()?,
            },
            4 => ListModification::SubtractView(r.ue()?.saturating_add(1)),
            5 => ListModification::AddView(r.ue()?.saturating_add(1)),
            _ => return Ok(commands),
        });
        if commands.len() > usize::from(active) {
            return Err(Error::Invalid("ref_pic_list_modification"));
        }
    }
}

fn parse_weights(r: &mut BitReader, active: &[u8], has_chroma: bool) -> Result<PredWeightTable> {
    let luma_log2_weight_denom = r.ue_max(7, "luma_log2_weight_denom")? as u8;
    let chroma_log2_weight_denom = if has_chroma {
        r.ue_max(7, "chroma_log2_weight_denom")? as u8
    } else {
        0
    };
    let mut weights = [Vec::new(), Vec::new()];
    for (list, &count) in weights.iter_mut().zip(active) {
        for _ in 0..count {
            let default = |denom: u8| (1i16 << denom, 0i8);
            let chroma = default(chroma_log2_weight_denom);
            let mut entry = [default(luma_log2_weight_denom), chroma, chroma];
            let (luma, chroma) = entry.split_at_mut(1);
            for (components, present) in [(luma, true), (chroma, has_chroma)] {
                if present && r.flag()? {
                    for component in components {
                        *component = (
                            r.se_range(-128, 127, "prediction weight")? as i16,
                            r.se_range(-128, 127, "prediction offset")? as i8,
                        );
                    }
                }
            }
            list.push(entry);
        }
    }
    Ok(PredWeightTable {
        luma_log2_weight_denom,
        chroma_log2_weight_denom,
        weights,
    })
}

fn parse_marking(r: &mut BitReader, idr: bool) -> Result<RefPicMarking> {
    /// More than a conforming stream can need: each of up to 32 fields can be
    /// unmarked and reassigned once.
    const MAX_OPERATIONS: usize = 66;

    if idr {
        return Ok(RefPicMarking::Idr {
            no_output_of_prior_pics_flag: r.flag()?,
            long_term_reference_flag: r.flag()?,
        });
    }
    if !r.flag()? {
        return Ok(RefPicMarking::SlidingWindow);
    }
    let mut operations = Vec::new();
    loop {
        operations.push(match r.ue_max(6, "memory_management_control_operation")? {
            0 => return Ok(RefPicMarking::Adaptive(operations)),
            1 => MarkingOperation::UnmarkShortTerm {
                difference_of_pic_nums: r.ue()?.saturating_add(1),
            },
            2 => MarkingOperation::UnmarkLongTerm {
                long_term_pic_num: r.ue()?,
            },
            3 => MarkingOperation::ShortTermToLongTerm {
                difference_of_pic_nums: r.ue()?.saturating_add(1),
                long_term_frame_idx: r.ue_max(15, "long_term_frame_idx")?,
            },
            4 => MarkingOperation::SetMaxLongTermIndex(
                r.ue_max(16, "max_long_term_frame_idx_plus1")?
                    .checked_sub(1),
            ),
            5 => MarkingOperation::UnmarkAll,
            _ => MarkingOperation::CurrentToLongTerm {
                long_term_frame_idx: r.ue_max(15, "long_term_frame_idx")?,
            },
        });
        if operations.len() > MAX_OPERATIONS {
            return Err(Error::Invalid("dec_ref_pic_marking"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headers_of_random_bytes_do_not_panic() {
        let mut state = 7u32;
        let mut valid = [0; 3];
        for _ in 0..20_000 {
            let mut bytes = [0u8; 48];
            for byte in &mut bytes {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                // Mostly ones, which stand for small values.
                *byte = (state >> 24 | state >> 16) as u8;
            }
            bytes[0] = [66, 77, 100, 244][(state >> 9) as usize % 4];
            let Ok(sps) = Sps::parse(&bytes) else {
                continue;
            };
            valid[0] += 1;
            let Ok(pps) = Pps::parse(&bytes[9..], |_| sps.chroma_format_idc) else {
                continue;
            };
            valid[1] += 1;
            let nal = NalUnit::parse(&[&[0x41], &bytes[20..]].concat()).unwrap();
            valid[2] += usize::from(SliceHeader::parse(&nal, &sps, &pps).is_ok());
        }
        assert!(valid.iter().all(|&n| n > 50), "{valid:?}");
    }
}
