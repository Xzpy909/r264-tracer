//! Picture parameter sets (clause 7.3.2.2).

use crate::bits::BitReader;
use crate::error::{Error, Result};
use crate::sps::ScalingMatrix;

/// A picture parameter set.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(missing_docs)] // Fields are named after the syntax elements.
pub struct Pps {
    pub pic_parameter_set_id: u8,
    pub seq_parameter_set_id: u8,
    /// CABAC when set, CAVLC otherwise.
    pub entropy_coding_mode_flag: bool,
    pub bottom_field_pic_order_in_frame_present_flag: bool,
    /// `None` when there is a single slice group.
    pub slice_groups: Option<SliceGroups>,
    /// Default number of active references in list 0 and list 1.
    pub num_ref_idx_default_active: [u8; 2],
    pub weighted_pred_flag: bool,
    pub weighted_bipred_idc: u8,
    /// `26 + pic_init_qp_minus26`. Negative values occur above 8 bits.
    pub pic_init_qp: i8,
    pub pic_init_qs: i8,
    /// `chroma_qp_index_offset`, `second_chroma_qp_index_offset`.
    pub chroma_qp_index_offset: [i8; 2],
    pub deblocking_filter_control_present_flag: bool,
    pub constrained_intra_pred_flag: bool,
    pub redundant_pic_cnt_present_flag: bool,
    pub transform_8x8_mode_flag: bool,
    /// `None` when `pic_scaling_matrix_present_flag` is 0.
    pub scaling_matrix: Option<ScalingMatrix>,
}

/// Slice groups, also called flexible macroblock ordering.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(missing_docs)]
pub struct SliceGroups {
    pub count: u8,
    pub map: SliceGroupMap,
}

/// `slice_group_map_type` and its parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(missing_docs)]
pub enum SliceGroupMap {
    /// Type 0, with `run_length_minus1 + 1` for each group.
    Interleaved { run_lengths: Vec<u32> },
    /// Type 1.
    Dispersed,
    /// Type 2, with `top_left` and `bottom_right` for each group but the last.
    Foreground { rectangles: Vec<(u32, u32)> },
    /// Types 3 to 5: box-out, raster scan and wipe.
    Changing {
        map_type: u8,
        direction_flag: bool,
        change_rate: u32,
    },
    /// Type 6, with `slice_group_id` for each map unit.
    Explicit { ids: Vec<u8> },
}

impl Pps {
    /// Parses the RBSP of a picture parameter set.
    ///
    /// `chroma_format_idc` is that of the sequence parameter set it refers
    /// to. It only matters for the scaling lists of 4:4:4 streams.
    pub fn parse(rbsp: &[u8], chroma_format_idc: impl Fn(u8) -> u8) -> Result<Pps> {
        let r = &mut BitReader::new(rbsp);
        let pic_parameter_set_id = r.ue_max(255, "pic_parameter_set_id")? as u8;
        let seq_parameter_set_id = r.ue_max(31, "seq_parameter_set_id")? as u8;
        let entropy_coding_mode_flag = r.flag()?;
        let bottom_field_pic_order_in_frame_present_flag = r.flag()?;
        let slice_groups = match r.ue_max(7, "num_slice_groups_minus1")? {
            0 => None,
            n => Some(parse_slice_groups(r, n + 1)?),
        };
        let num_ref_idx_default_active = [
            1 + r.ue_max(31, "num_ref_idx_l0_default_active_minus1")? as u8,
            1 + r.ue_max(31, "num_ref_idx_l1_default_active_minus1")? as u8,
        ];
        let weighted_pred_flag = r.flag()?;
        let weighted_bipred_idc = r.bits(2)? as u8;
        if weighted_bipred_idc == 3 {
            return Err(Error::Invalid("weighted_bipred_idc"));
        }
        let pic_init_qp = 26 + r.se_range(-62, 25, "pic_init_qp_minus26")? as i8;
        let pic_init_qs = 26 + r.se_range(-26, 25, "pic_init_qs_minus26")? as i8;
        let cb_offset = r.se_range(-12, 12, "chroma_qp_index_offset")? as i8;
        let deblocking_filter_control_present_flag = r.flag()?;
        let constrained_intra_pred_flag = r.flag()?;
        let redundant_pic_cnt_present_flag = r.flag()?;

        let mut transform_8x8_mode_flag = false;
        let mut scaling_matrix = None;
        let mut cr_offset = cb_offset;
        if r.more_rbsp_data() {
            transform_8x8_mode_flag = r.flag()?;
            if r.flag()? {
                let count_8x8 = match (
                    transform_8x8_mode_flag,
                    chroma_format_idc(seq_parameter_set_id),
                ) {
                    (false, _) => 0,
                    (true, 3) => 6,
                    (true, _) => 2,
                };
                scaling_matrix = Some(ScalingMatrix::parse(r, count_8x8)?);
            }
            cr_offset = r.se_range(-12, 12, "second_chroma_qp_index_offset")? as i8;
        }

        Ok(Pps {
            pic_parameter_set_id,
            seq_parameter_set_id,
            entropy_coding_mode_flag,
            bottom_field_pic_order_in_frame_present_flag,
            slice_groups,
            num_ref_idx_default_active,
            weighted_pred_flag,
            weighted_bipred_idc,
            pic_init_qp,
            pic_init_qs,
            chroma_qp_index_offset: [cb_offset, cr_offset],
            deblocking_filter_control_present_flag,
            constrained_intra_pred_flag,
            redundant_pic_cnt_present_flag,
            transform_8x8_mode_flag,
            scaling_matrix,
        })
    }
}

fn parse_slice_groups(r: &mut BitReader, count: u32) -> Result<SliceGroups> {
    let map = match r.ue_max(6, "slice_group_map_type")? {
        0 => SliceGroupMap::Interleaved {
            run_lengths: (0..count)
                .map(|_| Ok(r.ue()?.saturating_add(1)))
                .collect::<Result<_>>()?,
        },
        1 => SliceGroupMap::Dispersed,
        2 => SliceGroupMap::Foreground {
            rectangles: (1..count)
                .map(|_| Ok((r.ue()?, r.ue()?)))
                .collect::<Result<_>>()?,
        },
        map_type @ 3..=5 => SliceGroupMap::Changing {
            map_type: map_type as u8,
            direction_flag: r.flag()?,
            change_rate: r.ue()?.saturating_add(1),
        },
        _ => {
            // Not reserved up front: the size is not to be trusted.
            let size = r.ue()?.saturating_add(1);
            let bits = u32::BITS - (count - 1).leading_zeros();
            SliceGroupMap::Explicit {
                ids: (0..size)
                    .map(|_| Ok(r.bits(bits)? as u8))
                    .collect::<Result<_>>()?,
            }
        }
    };
    Ok(SliceGroups {
        count: count as u8,
        map,
    })
}
