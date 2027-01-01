//! Parameter sets and slice headers (clause 7.3.2 and 7.3.3).

use super::bits::BitWriter;
use super::{EncodeError, Settings};

/// `log2_max_frame_num`.
const FRAME_NUM_BITS: u32 = 8;

/// `pic_init_qp`.
const INITIAL_QP: i32 = 26;

/// What decoders have to be able to do (Table A-1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Level {
    /// `level_idc`, which is ten times the number.
    pub idc: u8,
    /// `MaxMBPS`: macroblocks in a second.
    speed: u64,
    /// `MaxFS`: macroblocks in a frame.
    frame_size: u64,
    /// `MaxDpbMbs`: macroblocks in all reference pictures.
    references: u64,
    /// The limit for the vertical part of motion vectors in luma samples. It is
    /// larger from level 6 on, but that is of no use here.
    pub vertical_range: i16,
}

const fn level(
    idc: u8,
    speed: u64,
    frame_size: u64,
    references: u64,
    vertical_range: i16,
) -> Level {
    Level {
        idc,
        speed,
        frame_size,
        references,
        vertical_range,
    }
}

/// Of levels that only differ in the bit rate, this has the highest, because the
/// bit rate is not known in advance.
const LEVELS: [Level; 16] = [
    level(10, 1_485, 99, 396, 64),
    level(11, 3_000, 396, 900, 128),
    level(12, 6_000, 396, 2_376, 128),
    level(20, 11_880, 396, 2_376, 128),
    level(21, 19_800, 792, 4_752, 256),
    level(22, 20_250, 1_620, 8_100, 256),
    level(30, 40_500, 1_620, 8_100, 256),
    level(31, 108_000, 3_600, 18_000, 512),
    level(32, 216_000, 5_120, 20_480, 512),
    level(41, 245_760, 8_192, 32_768, 512),
    level(42, 522_240, 8_704, 34_816, 512),
    level(50, 589_824, 22_080, 110_400, 512),
    level(51, 983_040, 36_864, 184_320, 512),
    level(52, 2_073_600, 36_864, 184_320, 512),
    level(60, 4_177_920, 139_264, 696_320, 512),
    level(62, 16_711_680, 139_264, 696_320, 512),
];

/// The frame rate that counts for the level if there is none in the settings.
const DEFAULT_RATE: (u32, u32) = (30, 1);

impl Level {
    /// The lowest level for a size in macroblocks and a frame rate.
    fn for_size((width, height): (usize, usize), rate: (u32, u32)) -> Option<Level> {
        let [width, height] = [width, height].map(|size| size as u64);
        let count = width.checked_mul(height)?;
        LEVELS.into_iter().find(|level| {
            let longest = width.max(height);
            count <= level.frame_size
                && longest * longest <= 8 * level.frame_size
                && u128::from(count) * u128::from(rate.0)
                    <= u128::from(level.speed) * u128::from(rate.1)
        })
    }
}

/// What is the same for all pictures.
#[derive(Debug)]
pub(super) struct Headers {
    pub level: Level,
    /// `max_num_ref_frames`.
    pub references: u32,
    /// The RBSPs of the parameter sets.
    pub sps: Vec<u8>,
    pub pps: Vec<u8>,
}

/// What is different in each slice header.
#[derive(Debug, Clone, Copy)]
pub(super) struct SliceStart {
    /// Of the frames since the last IDR picture, which has number 0.
    pub frame_number: u32,
    /// Whether the number of IDR pictures before it is odd.
    pub is_odd_idr: bool,
    pub qp: u8,
    /// How many pictures a P slice can be predicted from, and what the PPS says.
    pub references: u32,
    pub default_references: u32,
}

impl SliceStart {
    pub fn is_idr(&self) -> bool {
        self.frame_number == 0
    }

    /// The first byte of the NAL unit.
    pub fn nal_header(&self) -> u8 {
        if self.is_idr() { 0x65 } else { 0x41 }
    }

    /// The slice header without anything after it.
    pub fn write(&self) -> BitWriter {
        let mut w = BitWriter::default();
        // first_mb_in_slice, slice_type (all slices of the picture are of the
        // same) and pic_parameter_set_id.
        w.ue(0).ue(if self.is_idr() { 7 } else { 5 }).ue(0);
        w.bits(FRAME_NUM_BITS, self.frame_number % (1 << FRAME_NUM_BITS));
        if self.is_idr() {
            // idr_pic_id has to differ from that of the last picture.
            w.ue(self.is_odd_idr.into());
            // no_output_of_prior_pics_flag, long_term_reference_flag
            w.flag(false).flag(false);
        } else {
            // num_ref_idx_active_override_flag, num_ref_idx_l0_active_minus1
            let is_different = self.references != self.default_references;
            w.flag(is_different);
            if is_different {
                w.ue(self.references - 1);
            }
            // ref_pic_list_modification_flag_l0, adaptive_ref_pic_marking_mode_flag
            w.flag(false).flag(false);
            // cabac_init_idc
            w.ue(0);
        }
        w.se(i32::from(self.qp) - INITIAL_QP);
        w
    }
}

impl Headers {
    pub fn new(settings: &Settings) -> Result<Headers, EncodeError> {
        let Settings { width, height, .. } = *settings;
        let size = (width.div_ceil(16), height.div_ceil(16));
        let rate = settings.frame_rate.unwrap_or(DEFAULT_RATE);
        let level = Level::for_size(size, rate).ok_or(EncodeError::TooLarge)?;
        let possible = level.references / (size.0 * size.1) as u64;
        let references = u64::from(settings.reference_frames).min(possible) as u32;
        Ok(Headers {
            level,
            references,
            sps: sps(settings, level, references),
            pps: pps(references),
        })
    }
}

fn sps(settings: &Settings, level: Level, references: u32) -> Vec<u8> {
    let Settings { width, height, .. } = *settings;
    let in_mbs = |size: usize| size.div_ceil(16) as u32;
    let mut w = BitWriter::default();
    // profile_idc for High, constraint flags
    w.bits(8, 100).bits(8, 0).bits(8, level.idc.into());
    // seq_parameter_set_id, chroma_format_idc for 4:2:0, bit_depth_luma_minus8 and
    // bit_depth_chroma_minus8
    w.ue(0).ue(1).ue(0).ue(0);
    // qpprime_y_zero_transform_bypass_flag, seq_scaling_matrix_present_flag
    w.flag(false).flag(false);
    w.ue(FRAME_NUM_BITS - 4);
    // pic_order_cnt_type: frames come in the order in which they are shown.
    w.ue(2);
    // max_num_ref_frames, gaps_in_frame_num_value_allowed_flag
    w.ue(references).flag(false);
    w.ue(in_mbs(width) - 1).ue(in_mbs(height) - 1);
    // frame_mbs_only_flag, direct_8x8_inference_flag
    w.flag(true).flag(true);
    let [right, bottom] = [width, height].map(|size| (size.next_multiple_of(16) - size) as u32 / 2);
    let is_cropped = right > 0 || bottom > 0;
    w.flag(is_cropped);
    if is_cropped {
        w.ue(0).ue(right).ue(0).ue(bottom);
    }

    // vui_parameters_present_flag. Aspect ratio, overscan, video signal type and
    // location of chroma samples are not there.
    w.flag(true).bits(4, 0);
    w.flag(settings.frame_rate.is_some());
    if let Some((frames, seconds)) = settings.frame_rate {
        // A tick is the length of a field. Timestamps can still differ, so
        // fixed_frame_rate_flag is 0.
        w.bits(32, seconds).bits(32, 2 * frames).flag(false);
    }
    // Parameters for NAL and VCL bit streams, pic_struct_present_flag
    w.bits(3, 0);
    // bitstream_restriction_flag, motion_vectors_over_pic_boundaries_flag,
    // max_bytes_per_pic_denom and max_bits_per_mb_denom (no limit)
    w.flag(true).flag(true).ue(0).ue(0);
    // log2_max_mv_length_horizontal and vertical, in quarters of a sample
    w.ue(13);
    w.ue((level.vertical_range as u32 * 4).ilog2());
    // max_num_reorder_frames: decoders can show each frame at once.
    w.ue(0);
    // max_dec_frame_buffering
    w.ue(references);
    w.finish()
}

fn pps(references: u32) -> Vec<u8> {
    let mut w = BitWriter::default();
    // pic_parameter_set_id, seq_parameter_set_id, entropy_coding_mode_flag and
    // bottom_field_pic_order_in_frame_present_flag
    w.ue(0).ue(0).flag(true).flag(false);
    // num_slice_groups_minus1, number of references minus 1 for both lists
    w.ue(0).ue(references - 1).ue(0);
    // weighted_pred_flag, weighted_bipred_idc
    w.flag(false).bits(2, 0);
    // pic_init_qp_minus26, pic_init_qs_minus26, chroma_qp_index_offset
    w.se(INITIAL_QP - 26).se(0).se(0);
    // deblocking_filter_control_present_flag, constrained_intra_pred_flag and
    // redundant_pic_cnt_present_flag
    w.flag(false).flag(false).flag(false);
    // transform_8x8_mode_flag, pic_scaling_matrix_present_flag and
    // second_chroma_qp_index_offset
    w.flag(true).flag(false).se(0);
    w.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels() {
        let level = |width, height, rate| {
            let size = (usize::div_ceil(width, 16), usize::div_ceil(height, 16));
            Level::for_size(size, (rate, 1)).map(|level| level.idc)
        };
        assert_eq!(level(176, 144, 15), Some(10));
        assert_eq!(level(720, 576, 25), Some(30));
        assert_eq!(level(1280, 720, 30), Some(31));
        assert_eq!(level(1920, 1080, 30), Some(41));
        assert_eq!(level(1920, 1080, 60), Some(42));
        assert_eq!(level(2560, 1440, 60), Some(51));
        assert_eq!(level(3840, 2160, 60), Some(52));
        assert_eq!(level(7680, 4320, 120), Some(62));
        // A small picture can still be too wide.
        assert_eq!(level(4112, 16, 1), Some(42));
        assert_eq!(level(4096, 16, 1), Some(41));
        assert_eq!(level(16_880, 16, 1), Some(60));
        assert_eq!(level(16_896, 16, 1), None);
        assert_eq!(level(7680, 4320, 1000), None);
    }
}
