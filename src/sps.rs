//! Sequence parameter sets (clause 7.3.2.1 and Annex E).

use crate::bits::BitReader;
use crate::error::{Error, Result};
use crate::frame::ChromaFormat;
use crate::sample::Format;

/// Largest width or height in macroblocks: `Sqrt(MaxFS * 8)` at level 6.2.
const MAX_MBS_PER_SIDE: u32 = 1055;
/// `MaxFS` at level 6.2, the largest frame size any level allows.
const MAX_FRAME_MBS: u32 = 139_264;

/// A sequence parameter set.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(missing_docs)] // Fields are named after the syntax elements.
pub struct Sps {
    pub profile_idc: u8,
    /// `constraint_set0_flag` is the most significant bit.
    pub constraint_flags: u8,
    pub level_idc: u8,
    pub seq_parameter_set_id: u8,
    pub chroma_format_idc: u8,
    pub separate_colour_plane_flag: bool,
    pub bit_depth_luma: u8,
    pub bit_depth_chroma: u8,
    pub qpprime_y_zero_transform_bypass_flag: bool,
    /// `None` when `seq_scaling_matrix_present_flag` is 0.
    pub scaling_matrix: Option<ScalingMatrix>,
    pub log2_max_frame_num: u8,
    pub pic_order_cnt: PicOrderCntType,
    pub max_num_ref_frames: u8,
    pub gaps_in_frame_num_value_allowed_flag: bool,
    pub pic_width_in_mbs: u32,
    pub pic_height_in_map_units: u32,
    pub frame_mbs_only_flag: bool,
    pub mb_adaptive_frame_field_flag: bool,
    pub direct_8x8_inference_flag: bool,
    pub crop: Crop,
    /// Also `None` when the VUI is damaged: decoding can do without it.
    pub vui: Option<Vui>,
    /// If this is for an alpha plane, see [`Sps::of_alpha`].
    pub(crate) alpha: Option<AlphaFormat>,
}

/// How picture order counts are coded (`pic_order_cnt_type`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(missing_docs)]
pub enum PicOrderCntType {
    /// Type 0: the slice header has the low bits.
    Lsb { log2_max_pic_order_cnt_lsb: u8 },
    /// Type 1: a repeating pattern plus corrections.
    Cycle {
        delta_pic_order_always_zero_flag: bool,
        offset_for_non_ref_pic: i32,
        offset_for_top_to_bottom_field: i32,
        offset_for_ref_frame: Vec<i32>,
    },
    /// Type 2: output order is decoding order.
    DecodingOrder,
}

/// Cropping, in luma samples from each edge of the coded frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[allow(missing_docs)]
pub struct Crop {
    pub left: u32,
    pub right: u32,
    pub top: u32,
    pub bottom: u32,
}

/// One scaling list as it was sent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScalingList<const N: usize> {
    /// Not sent, so the fall-back rule applies (Table 7-2).
    FallBack,
    /// The default list of the standard is to be used.
    Default,
    /// The values in zig-zag order.
    Explicit([u8; N]),
}

/// The scaling lists of a parameter set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScalingMatrix {
    /// Intra Y, Cb, Cr, then Inter Y, Cb, Cr.
    pub lists_4x4: [ScalingList<16>; 6],
    /// Intra Y, Inter Y, then the same for Cb and Cr (4:4:4 only).
    pub lists_8x8: [ScalingList<64>; 6],
}

impl ScalingMatrix {
    /// Reads the lists, of which `count_8x8` can be 8x8 lists.
    pub(crate) fn parse(r: &mut BitReader, count_8x8: usize) -> Result<Self> {
        let mut matrix = ScalingMatrix {
            lists_4x4: [const { ScalingList::FallBack }; 6],
            lists_8x8: [const { ScalingList::FallBack }; 6],
        };
        for list in &mut matrix.lists_4x4 {
            if r.flag()? {
                *list = parse_scaling_list(r)?;
            }
        }
        for list in &mut matrix.lists_8x8[..count_8x8] {
            if r.flag()? {
                *list = parse_scaling_list(r)?;
            }
        }
        Ok(matrix)
    }
}

/// `scaling_list()` (clause 7.3.2.1.1.1).
fn parse_scaling_list<const N: usize>(r: &mut BitReader) -> Result<ScalingList<N>> {
    let mut list = [0u8; N];
    let mut last = 8u8;
    for j in 0..N {
        let delta = r.se_range(-128, 127, "delta_scale")?;
        let next = last.wrapping_add(delta as u8);
        if next == 0 {
            if j == 0 {
                return Ok(ScalingList::Default);
            }
            // The rest of the list repeats the last value.
            list[j..].fill(last);
            break;
        }
        list[j] = next;
        last = next;
    }
    Ok(ScalingList::Explicit(list))
}

/// Video usability information (Annex E).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[allow(missing_docs)]
pub struct Vui {
    /// Width and height of a sample, or `None` if unspecified.
    pub sample_aspect_ratio: Option<(u16, u16)>,
    pub video_full_range_flag: bool,
    /// `None` when the stream does not describe its colours.
    pub colour_description: Option<ColourDescription>,
    pub timing: Option<Timing>,
    /// `None` without parameters of the hypothetical reference decoder.
    pub delay_lengths: Option<DelayLengths>,
    /// Whether SEI messages tell how to show each picture.
    pub pic_struct_present_flag: bool,
    pub bitstream_restriction: Option<BitstreamRestriction>,
}

/// What the colours of a video mean. The codes are those of Tables E-3 to E-5,
/// which are the same as in other video formats (ITU-T H.273). 1 stands for
/// BT.709 in all three, which is what most HD video has, and 2 for unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(missing_docs)]
pub struct ColourDescription {
    pub colour_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
}

/// Timing information. A frame lasts two ticks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(missing_docs)]
pub struct Timing {
    pub num_units_in_tick: u32,
    pub time_scale: u32,
    pub fixed_frame_rate_flag: bool,
}

/// Widths in bits of numbers in picture timing SEI messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(missing_docs)]
pub struct DelayLengths {
    pub cpb_removal_delay: u8,
    pub dpb_output_delay: u8,
    pub time_offset: u8,
}

/// The restrictions that matter for output order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(missing_docs)]
pub struct BitstreamRestriction {
    pub max_num_reorder_frames: u32,
    pub max_dec_frame_buffering: u32,
}

impl Sps {
    /// Parses the RBSP of a sequence parameter set.
    pub fn parse(rbsp: &[u8]) -> Result<Sps> {
        Sps::read(&mut BitReader::new(rbsp))
    }

    /// Reads `seq_parameter_set_data()`.
    pub(crate) fn read(r: &mut BitReader) -> Result<Sps> {
        let profile_idc = r.bits(8)? as u8;
        let constraint_flags = r.bits(8)? as u8;
        let level_idc = r.bits(8)? as u8;
        let seq_parameter_set_id = r.ue_max(31, "seq_parameter_set_id")? as u8;

        let mut chroma_format_idc = 1;
        let mut separate_colour_plane_flag = false;
        let mut bit_depth_luma = 8;
        let mut bit_depth_chroma = 8;
        let mut qpprime_y_zero_transform_bypass_flag = false;
        let mut scaling_matrix = None;
        if matches!(
            profile_idc,
            100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
        ) {
            chroma_format_idc = r.ue_max(3, "chroma_format_idc")? as u8;
            if chroma_format_idc == 3 {
                separate_colour_plane_flag = r.flag()?;
            }
            bit_depth_luma = 8 + r.ue_max(6, "bit_depth_luma_minus8")? as u8;
            bit_depth_chroma = 8 + r.ue_max(6, "bit_depth_chroma_minus8")? as u8;
            qpprime_y_zero_transform_bypass_flag = r.flag()?;
            if r.flag()? {
                let count_8x8 = if chroma_format_idc == 3 { 6 } else { 2 };
                scaling_matrix = Some(ScalingMatrix::parse(r, count_8x8)?);
            }
        }

        let log2_max_frame_num = 4 + r.ue_max(12, "log2_max_frame_num_minus4")? as u8;
        let pic_order_cnt = match r.ue_max(2, "pic_order_cnt_type")? {
            0 => PicOrderCntType::Lsb {
                log2_max_pic_order_cnt_lsb: 4 + r.ue_max(12, "log2_max_pic_order_cnt_lsb_minus4")?
                    as u8,
            },
            1 => {
                let delta_pic_order_always_zero_flag = r.flag()?;
                let offset_for_non_ref_pic = r.se()?;
                let offset_for_top_to_bottom_field = r.se()?;
                let count = r.ue_max(255, "num_ref_frames_in_pic_order_cnt_cycle")?;
                PicOrderCntType::Cycle {
                    delta_pic_order_always_zero_flag,
                    offset_for_non_ref_pic,
                    offset_for_top_to_bottom_field,
                    offset_for_ref_frame: (0..count).map(|_| r.se()).collect::<Result<_>>()?,
                }
            }
            _ => PicOrderCntType::DecodingOrder,
        };
        let max_num_ref_frames = r.ue_max(16, "max_num_ref_frames")? as u8;
        let gaps_in_frame_num_value_allowed_flag = r.flag()?;

        let pic_width_in_mbs = 1 + r.ue_max(MAX_MBS_PER_SIDE - 1, "picture width")?;
        let pic_height_in_map_units = 1 + r.ue_max(MAX_MBS_PER_SIDE - 1, "picture height")?;
        let frame_mbs_only_flag = r.flag()?;
        let fields = if frame_mbs_only_flag { 1 } else { 2 };
        let height_in_mbs = pic_height_in_map_units * fields;
        if height_in_mbs > MAX_MBS_PER_SIDE || pic_width_in_mbs * height_in_mbs > MAX_FRAME_MBS {
            return Err(Error::Invalid("picture size"));
        }
        let mb_adaptive_frame_field_flag = !frame_mbs_only_flag && r.flag()?;
        let direct_8x8_inference_flag = r.flag()?;

        let mut crop = Crop::default();
        if r.flag()? {
            let (sub_width, sub_height) = match (chroma_format_idc, separate_colour_plane_flag) {
                (1, _) => (2, 2),
                (2, _) => (2, 1),
                _ => (1, 1),
            };
            let unit_x = sub_width;
            let unit_y = sub_height * fields;
            // Every offset is bounded, so the sums below cannot overflow.
            let max = 16 * MAX_MBS_PER_SIDE;
            crop.left = unit_x * r.ue_max(max, "frame cropping")?;
            crop.right = unit_x * r.ue_max(max, "frame cropping")?;
            crop.top = unit_y * r.ue_max(max, "frame cropping")?;
            crop.bottom = unit_y * r.ue_max(max, "frame cropping")?;
            if crop.left + crop.right >= pic_width_in_mbs * 16
                || crop.top + crop.bottom >= height_in_mbs * 16
            {
                return Err(Error::Invalid("frame cropping"));
            }
        }
        let vui = if r.flag()? { parse_vui(r).ok() } else { None };

        Ok(Sps {
            profile_idc,
            constraint_flags,
            level_idc,
            seq_parameter_set_id,
            chroma_format_idc,
            separate_colour_plane_flag,
            bit_depth_luma,
            bit_depth_chroma,
            qpprime_y_zero_transform_bypass_flag,
            scaling_matrix,
            log2_max_frame_num,
            pic_order_cnt,
            max_num_ref_frames,
            gaps_in_frame_num_value_allowed_flag,
            pic_width_in_mbs,
            pic_height_in_map_units,
            frame_mbs_only_flag,
            mb_adaptive_frame_field_flag,
            direct_8x8_inference_flag,
            crop,
            vui,
            alpha: None,
        })
    }

    /// That of the samples in frames, where chroma that is not in the stream
    /// has the depth of luma.
    pub(crate) fn format(&self) -> Format {
        Format {
            luma_depth: self.bit_depth_luma,
            chroma_depth: match self.chroma_array_type() {
                0 => self.bit_depth_luma,
                _ => self.bit_depth_chroma,
            },
            chroma: match self.chroma_array_type() {
                2 => ChromaFormat::Yuv422,
                3 => ChromaFormat::Yuv444,
                _ => ChromaFormat::Yuv420,
            },
            is_single_plane: self.separate_colour_plane_flag,
        }
    }

    /// `ChromaArrayType`.
    pub fn chroma_array_type(&self) -> u8 {
        if self.separate_colour_plane_flag {
            0
        } else {
            self.chroma_format_idc
        }
    }

    /// The parameters of the alpha plane that goes with the video, given the extension
    /// of this parameter set. It is a picture without chroma. `None` if there is none.
    pub(crate) fn of_alpha(&self, extension: &SpsExtension) -> Option<Sps> {
        let alpha = extension.alpha?;
        Some(Sps {
            chroma_format_idc: 0,
            separate_colour_plane_flag: false,
            bit_depth_luma: alpha.bit_depth,
            alpha: Some(alpha),
            ..self.clone()
        })
    }

    /// `FrameHeightInMbs`.
    pub fn frame_height_in_mbs(&self) -> u32 {
        self.pic_height_in_map_units * if self.frame_mbs_only_flag { 1 } else { 2 }
    }
}

/// What the samples of an alpha plane mean.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AlphaFormat {
    pub bit_depth: u8,
    /// Whether the picture is multiplied by it already.
    pub is_premultiplied: bool,
    /// `alpha_incr_flag`
    pub is_incremented: bool,
    pub opaque_value: u16,
    pub transparent_value: u16,
}

/// A sequence parameter set extension (clause 7.3.2.1.2).
#[derive(Debug)]
pub(crate) struct SpsExtension {
    pub seq_parameter_set_id: u8,
    /// `None` if there are no auxiliary pictures or if they are for something else.
    pub alpha: Option<AlphaFormat>,
}

impl SpsExtension {
    pub fn parse(rbsp: &[u8]) -> Result<SpsExtension> {
        let r = &mut BitReader::new(rbsp);
        let seq_parameter_set_id = r.ue_max(31, "seq_parameter_set_id")? as u8;
        let aux_format_idc = r.ue()?;
        let mut alpha = None;
        if let 1 | 2 = aux_format_idc {
            let extra_bits = r.ue_max(4, "bit_depth_aux_minus8")?;
            let format = AlphaFormat {
                bit_depth: 8 + extra_bits as u8,
                is_premultiplied: aux_format_idc == 2,
                is_incremented: r.flag()?,
                opaque_value: r.bits(9 + extra_bits)? as u16,
                transparent_value: r.bits(9 + extra_bits)? as u16,
            };
            // Without a difference it is not for blending.
            alpha = (format.opaque_value != format.transparent_value).then_some(format);
        }
        Ok(SpsExtension {
            seq_parameter_set_id,
            alpha,
        })
    }
}

fn parse_vui(r: &mut BitReader) -> Result<Vui> {
    /// Table E-1, from `aspect_ratio_idc` 1.
    const ASPECT_RATIOS: [(u16, u16); 16] = [
        (1, 1),
        (12, 11),
        (10, 11),
        (16, 11),
        (40, 33),
        (24, 11),
        (20, 11),
        (32, 11),
        (80, 33),
        (18, 11),
        (15, 11),
        (64, 33),
        (160, 99),
        (4, 3),
        (3, 2),
        (2, 1),
    ];

    let mut vui = Vui::default();
    if r.flag()? {
        vui.sample_aspect_ratio = match r.bits(8)? as usize {
            255 => {
                let ratio = (r.bits(16)? as u16, r.bits(16)? as u16);
                (ratio.0 != 0 && ratio.1 != 0).then_some(ratio)
            }
            idc => idc
                .checked_sub(1)
                .and_then(|i| ASPECT_RATIOS.get(i).copied()),
        };
    }
    if r.flag()? {
        r.flag()?; // overscan_appropriate_flag
    }
    if r.flag()? {
        r.bits(3)?; // video_format
        vui.video_full_range_flag = r.flag()?;
        if r.flag()? {
            vui.colour_description = Some(ColourDescription {
                colour_primaries: r.bits(8)? as u8,
                transfer_characteristics: r.bits(8)? as u8,
                matrix_coefficients: r.bits(8)? as u8,
            });
        }
    }
    if r.flag()? {
        r.ue()?; // chroma_sample_loc_type_top_field
        r.ue()?; // chroma_sample_loc_type_bottom_field
    }
    if r.flag()? {
        vui.timing = Some(Timing {
            num_units_in_tick: r.bits(32)?,
            time_scale: r.bits(32)?,
            fixed_frame_rate_flag: r.flag()?,
        });
    }
    // For NAL units and for slices only. If both are there, the lengths are the
    // same.
    for _ in 0..2 {
        if r.flag()? {
            vui.delay_lengths = Some(parse_hrd(r)?);
        }
    }
    if vui.delay_lengths.is_some() {
        r.flag()?; // low_delay_hrd_flag
    }
    vui.pic_struct_present_flag = r.flag()?;
    if r.flag()? {
        r.flag()?; // motion_vectors_over_pic_boundaries_flag
        r.ue()?; // max_bytes_per_pic_denom
        r.ue()?; // max_bits_per_mb_denom
        r.ue()?; // log2_max_mv_length_horizontal
        r.ue()?; // log2_max_mv_length_vertical
        let max_num_reorder_frames = r.ue()?;
        let max_dec_frame_buffering = r.ue_max(16, "max_dec_frame_buffering")?;
        if max_num_reorder_frames > max_dec_frame_buffering {
            return Err(Error::Invalid("max_num_reorder_frames"));
        }
        vui.bitstream_restriction = Some(BitstreamRestriction {
            max_num_reorder_frames,
            max_dec_frame_buffering,
        });
    }
    Ok(vui)
}

/// `hrd_parameters()`, of which only the lengths at the end are of use.
fn parse_hrd(r: &mut BitReader) -> Result<DelayLengths> {
    let count = 1 + r.ue_max(31, "cpb_cnt_minus1")?;
    r.bits(8)?; // bit_rate_scale, cpb_size_scale
    for _ in 0..count {
        r.ue()?; // bit_rate_value_minus1
        r.ue()?; // cpb_size_value_minus1
        r.flag()?; // cbr_flag
    }
    r.bits(5)?; // initial_cpb_removal_delay_length_minus1
    Ok(DelayLengths {
        cpb_removal_delay: 1 + r.bits(5)? as u8,
        dpb_output_delay: 1 + r.bits(5)? as u8,
        time_offset: r.bits(5)? as u8,
    })
}
