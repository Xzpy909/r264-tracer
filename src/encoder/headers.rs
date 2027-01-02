//! Parameter sets and slice headers (clause 7.3.2 and 7.3.3).

use super::bits::{BitWriter, write_unit};
use super::detail::scaling_matrix;
use super::{EncodeError, MaxBitrate, Profile, Settings};
use crate::slice::PredWeightTable;
use crate::sps::{ASPECT_RATIOS, ScalingList};

/// `log2_max_frame_num`.
const FRAME_NUM_BITS: u32 = 8;

/// `log2_max_pic_order_cnt_lsb`. Pictures that are near each other in the stream are
/// less than half of what that can count apart.
const ORDER_BITS: u32 = 8;

/// The first bytes of NAL units with parameter sets.
pub(super) const SPS_HEADER: u8 = 0x67;
pub(super) const PPS_HEADER: u8 = 0x68;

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
    /// `MaxBR` and `MaxCPB`: bits in a second, and in the buffer before decoding. Both
    /// in thousands.
    bit_rate: u32,
    buffer: u32,
}

impl Level {
    /// `MaxMvsPer2Mb`: how many motion vectors two macroblocks in a row may have.
    pub fn vectors_in_two(&self) -> usize {
        // There is no limit below level 3, but that many is the most there can be.
        if self.idc > 30 { 16 } else { 32 }
    }
}

const fn level(
    idc: u8,
    speed: u64,
    frame_size: u64,
    references: u64,
    vertical_range: i16,
    (bit_rate, buffer): (u32, u32),
) -> Level {
    Level {
        idc,
        speed,
        frame_size,
        references,
        vertical_range,
        bit_rate,
        buffer,
    }
}

/// The bit rates are those for the High profile, in units of 1000 bits in a second.
const LEVELS: [Level; 19] = [
    level(10, 1_485, 99, 396, 64, (80, 218)),
    level(11, 3_000, 396, 900, 128, (240, 625)),
    level(12, 6_000, 396, 2_376, 128, (480, 1_250)),
    level(13, 11_880, 396, 2_376, 128, (960, 2_500)),
    level(20, 11_880, 396, 2_376, 128, (2_500, 2_500)),
    level(21, 19_800, 792, 4_752, 256, (5_000, 5_000)),
    level(22, 20_250, 1_620, 8_100, 256, (5_000, 5_000)),
    level(30, 40_500, 1_620, 8_100, 256, (12_500, 12_500)),
    level(31, 108_000, 3_600, 18_000, 512, (17_500, 17_500)),
    level(32, 216_000, 5_120, 20_480, 512, (25_000, 25_000)),
    level(40, 245_760, 8_192, 32_768, 512, (25_000, 31_250)),
    level(41, 245_760, 8_192, 32_768, 512, (62_500, 78_125)),
    level(42, 522_240, 8_704, 34_816, 512, (62_500, 78_125)),
    level(50, 589_824, 22_080, 110_400, 512, (168_750, 168_750)),
    level(51, 983_040, 36_864, 184_320, 512, (300_000, 300_000)),
    level(52, 2_073_600, 36_864, 184_320, 512, (300_000, 300_000)),
    level(60, 4_177_920, 139_264, 696_320, 512, (300_000, 300_000)),
    level(61, 8_355_840, 139_264, 696_320, 512, (600_000, 600_000)),
    level(
        62,
        16_711_680,
        139_264,
        696_320,
        512,
        (1_000_000, 1_000_000),
    ),
];

/// These are like the next one, but for lower bit rates. So they are only for streams
/// with a limit.
const FOR_LOW_BIT_RATES: [u8; 2] = [13, 40];

/// The frame rate that counts for the level if there is none in the settings.
const DEFAULT_RATE: (u32, u32) = (30, 1);

impl Level {
    /// The lowest level for a size in macroblocks, a frame rate, and a limit for the bit
    /// rate if there is one.
    fn for_size(
        (width, height): (usize, usize),
        rate: (u32, u32),
        limit: Option<MaxBitrate>,
        profile: Profile,
    ) -> Option<Level> {
        // Simpler profiles only have four fifths of the bit rates.
        let in_high = |bits: u32| match profile {
            Profile::High => bits.div_ceil(1000),
            _ => (u64::from(bits.div_ceil(1000)) * 5 / 4) as u32,
        };
        let [width, height] = [width, height].map(|size| size as u64);
        let count = width.checked_mul(height)?;
        LEVELS.into_iter().find(|level| {
            let longest = width.max(height);
            count <= level.frame_size
                && longest * longest <= 8 * level.frame_size
                && u128::from(count) * u128::from(rate.0)
                    <= u128::from(level.speed) * u128::from(rate.1)
                && match limit {
                    None => !FOR_LOW_BIT_RATES.contains(&level.idc),
                    Some(limit) => {
                        in_high(limit.bits_per_second) <= level.bit_rate
                            && in_high(limit.buffer) <= level.buffer
                    }
                }
        })
    }
}

/// What is the same for all pictures.
#[derive(Debug)]
pub(super) struct Headers {
    pub level: Level,
    /// `max_num_ref_frames`.
    pub kept: u32,
    /// From how many pictures P slices can be predicted, if they are there. B slices
    /// have at most as many in each list.
    pub references: u32,
    /// How many B-frames there can be in a row.
    pub b_frames: usize,
    /// How often the one in the middle of a row of B-frames can be a reference for
    /// each half of the others.
    pub b_levels: u32,
    pub has_cabac: bool,
    /// The RBSPs of the parameter sets.
    pub sps: Vec<u8>,
    pub pps: Vec<u8>,
}

/// What kind of picture it is, with what only that kind has in its slice header.
#[derive(Debug, Clone)]
pub(super) enum SliceKind {
    /// An IDR picture.
    Key {
        /// Whether the number of IDR pictures before it is odd.
        is_odd: bool,
    },
    P {
        /// From how many pictures it can be predicted.
        references: u32,
        /// The frame numbers that list 0 starts with, if it is not in the usual order.
        first: Vec<u32>,
        /// If the profile has them.
        weights: Option<PredWeightTable>,
    },
    B {
        /// How many there are in list 0 and 1. They are in the usual order.
        references: [u32; 2],
    },
}

/// What is different in each slice header.
#[derive(Debug, Clone)]
pub(super) struct SliceStart {
    pub kind: SliceKind,
    /// The number of reference pictures since the last IDR picture, which has number
    /// 0. Pictures that are not for reference have that of the next one.
    pub frame_number: u32,
    /// The place in the order in which pictures are shown, from the last IDR picture
    /// on. Each one counts twice, for its fields.
    pub order: u32,
    pub is_reference: bool,
    /// The frame number of a picture that is not going to be a reference any more.
    pub unused: Option<u32>,
    pub qp: u8,
    /// How many references a P slice has according to the PPS.
    pub default_references: u32,
    pub has_cabac: bool,
}

impl SliceStart {
    /// The first byte of the NAL unit.
    pub fn nal_header(&self) -> u8 {
        match self.kind {
            SliceKind::Key { .. } => 0x65,
            _ if self.is_reference => 0x41,
            _ => 0x01,
        }
    }

    /// The slice header without anything after it.
    pub fn write(&self) -> BitWriter {
        let mut w = BitWriter::default();
        // first_mb_in_slice, slice_type (all slices of the picture are of the
        // same) and pic_parameter_set_id.
        w.ue(0);
        w.ue(match self.kind {
            SliceKind::P { .. } => 5,
            SliceKind::B { .. } => 6,
            SliceKind::Key { .. } => 7,
        });
        w.ue(0);
        w.bits(FRAME_NUM_BITS, self.frame_number % (1 << FRAME_NUM_BITS));
        if let SliceKind::Key { is_odd } = self.kind {
            // idr_pic_id has to differ from that of the last picture.
            w.ue(is_odd.into());
        }
        w.bits(ORDER_BITS, self.order % (1 << ORDER_BITS));
        // num_ref_idx_active_override_flag, num_ref_idx_l0_active_minus1,
        // num_ref_idx_l1_active_minus1, and ref_pic_list_modification()
        match &self.kind {
            SliceKind::Key { .. } => {}
            SliceKind::P {
                references,
                first,
                weights,
            } => {
                let is_different = *references != self.default_references;
                w.flag(is_different);
                if is_different {
                    w.ue(references - 1);
                }
                self.write_list(&mut w, first);
                if let Some(weights) = weights {
                    write_weights(&mut w, weights);
                }
            }
            SliceKind::B { references } => {
                // direct_spatial_mv_pred_flag
                w.flag(true);
                let is_different = *references != [self.default_references, 1];
                w.flag(is_different);
                if is_different {
                    w.ue(references[0] - 1).ue(references[1] - 1);
                }
                w.flag(false).flag(false);
            }
        }
        if let SliceKind::Key { .. } = self.kind {
            // no_output_of_prior_pics_flag, long_term_reference_flag
            w.flag(false).flag(false);
        } else {
            if self.is_reference {
                // adaptive_ref_pic_marking_mode_flag
                w.flag(self.unused.is_some());
                if let Some(unused) = self.unused {
                    // memory_management_control_operation,
                    // difference_of_pic_nums_minus1, and the end of the list
                    w.ue(1).ue(self.frame_number - unused - 1).ue(0);
                }
            }
            if self.has_cabac {
                // cabac_init_idc
                w.ue(0);
            }
        }
        w.se(i32::from(self.qp) - INITIAL_QP);
        w
    }

    /// `ref_pic_list_modification()` for list 0.
    fn write_list(&self, w: &mut BitWriter, first: &[u32]) {
        w.flag(!first.is_empty());
        if first.is_empty() {
            return;
        }
        let mut last = self.frame_number;
        for &number in first {
            // modification_of_pic_nums_idc, abs_diff_pic_num_minus1
            w.ue(u32::from(number > last));
            w.ue(number.abs_diff(last) - 1);
            last = number;
        }
        w.ue(3);
    }
}

/// `pred_weight_table()` for list 0.
fn write_weights(w: &mut BitWriter, table: &PredWeightTable) {
    let denominators = [table.luma_log2_weight_denom, table.chroma_log2_weight_denom];
    w.ue(denominators[0].into()).ue(denominators[1].into());
    for weights in &table.weights[0] {
        let (luma, chroma) = weights.split_at(1);
        for (weights, denominator) in [luma, chroma].into_iter().zip(denominators) {
            let is_weighted = weights
                .iter()
                .any(|&weight| weight != (1 << denominator, 0));
            w.flag(is_weighted);
            if is_weighted {
                for &(weight, offset) in weights {
                    w.se(weight.into()).se(offset.into());
                }
            }
        }
    }
}

impl Headers {
    pub fn new(settings: &Settings) -> Result<Headers, EncodeError> {
        let Settings { width, height, .. } = *settings;
        let size = (width.div_ceil(16), height.div_ceil(16));
        let rate = settings.frame_rate.unwrap_or(DEFAULT_RATE);
        let profile = settings.profile;
        let level = Level::for_size(size, rate, settings.max_bitrate, profile)
            .ok_or(EncodeError::TooLarge)?;
        let possible = (level.references / (size.0 * size.1) as u64).min(16) as u32;

        // B-frames need the pictures on both sides, and one more for each level.
        let has_b_frames = possible >= 2 && profile != Profile::Baseline;
        let b_frames = if has_b_frames { settings.b_frames } else { 0 };
        let wanted_levels = (u32::from(b_frames) + 1).ilog2().saturating_sub(1);
        let b_levels = wanted_levels.min(possible.saturating_sub(2));
        let needed = if b_frames > 0 { 2 + b_levels } else { 1 };
        let references = u32::from(settings.reference_frames).min(possible);
        let mut headers = Headers {
            level,
            kept: references.max(needed),
            references,
            b_frames: b_frames.into(),
            b_levels,
            has_cabac: settings.cabac && profile != Profile::Baseline,
            sps: Vec::new(),
            pps: Vec::new(),
        };
        headers.sps = sps(settings, &headers);
        headers.pps = pps(settings, &headers);
        Ok(headers)
    }

    /// `max_num_reorder_frames`: the next P-frame and the B-frames that are references
    /// come before those that are shown earlier.
    pub fn reordered(&self) -> u32 {
        if self.b_frames > 0 {
            1 + self.b_levels
        } else {
            0
        }
    }

    /// The `AVCDecoderConfigurationRecord` (ISO/IEC 14496-15) for a stream whose NAL
    /// units come after their length in four bytes.
    pub fn config(&self, profile: Profile) -> Vec<u8> {
        // The version, and what comes first in the SPS: profile, constraint flags and
        // level. Then the size of a length minus 1 and the number of SPSs, with bits
        // above them that are always 1.
        let mut config = vec![1, self.sps[0], self.sps[1], self.sps[2], 0xff, 0xe0 | 1];
        let mut add = |header: u8, rbsp: &[u8]| {
            let mut unit = Vec::new();
            write_unit(&mut unit, header, rbsp);
            config.extend((unit.len() as u16).to_be_bytes());
            config.extend(unit);
            // After the SPS comes the number of PPSs.
            if header == SPS_HEADER {
                config.push(1);
            }
        };
        add(SPS_HEADER, &self.sps);
        add(PPS_HEADER, &self.pps);
        if profile == Profile::High {
            // 4:2:0, 8 bits for luma and for chroma, and no extensions of the SPS
            config.extend([0xfc | 1, 0xf8, 0xf8, 0]);
        }
        config
    }
}

fn sps(settings: &Settings, headers: &Headers) -> Vec<u8> {
    let Settings { width, height, .. } = *settings;
    let in_mbs = |size: usize| size.div_ceil(16) as u32;
    let mut w = BitWriter::default();
    // profile_idc and constraint flags. Those of Baseline say that decoders for Main can
    // show it, too.
    let (profile, flags) = match settings.profile {
        Profile::Baseline => (66, 0b1100_0000),
        Profile::Main => (77, 0b0100_0000),
        Profile::High => (100, 0),
    };
    w.bits(8, profile).bits(8, flags);
    w.bits(8, headers.level.idc.into());
    // seq_parameter_set_id
    w.ue(0);
    if settings.profile == Profile::High {
        // chroma_format_idc for 4:2:0, bit_depth_luma_minus8 and bit_depth_chroma_minus8
        w.ue(1).ue(0).ue(0);
        // qpprime_y_zero_transform_bypass_flag, seq_scaling_matrix_present_flag
        w.flag(false).flag(false);
    }
    w.ue(FRAME_NUM_BITS - 4);
    // pic_order_cnt_type
    w.ue(0).ue(ORDER_BITS - 4);
    // max_num_ref_frames, gaps_in_frame_num_value_allowed_flag
    w.ue(headers.kept).flag(false);
    w.ue(in_mbs(width) - 1).ue(in_mbs(height) - 1);
    // frame_mbs_only_flag, direct_8x8_inference_flag
    w.flag(true).flag(true);
    let [right, bottom] = [width, height].map(|size| (size.next_multiple_of(16) - size) as u32 / 2);
    let is_cropped = right > 0 || bottom > 0;
    w.flag(is_cropped);
    if is_cropped {
        w.ue(0).ue(right).ue(0).ue(bottom);
    }

    // vui_parameters_present_flag
    w.flag(true);
    w.flag(settings.sample_aspect_ratio.is_some());
    if let Some(ratio) = settings.sample_aspect_ratio {
        match ASPECT_RATIOS.iter().position(|&other| other == ratio) {
            Some(place) => w.bits(8, 1 + place as u32),
            None => w
                .bits(8, 255)
                .bits(16, ratio.0.into())
                .bits(16, ratio.1.into()),
        };
    }
    // overscan_info_present_flag
    w.flag(false);
    let colours = settings.colour_description;
    // video_signal_type_present_flag
    let has_signal_type = settings.is_full_range || colours.is_some();
    w.flag(has_signal_type);
    if has_signal_type {
        // video_format (unspecified)
        w.bits(3, 5).flag(settings.is_full_range);
        w.flag(colours.is_some());
        if let Some(colours) = colours {
            w.bits(8, colours.colour_primaries.into());
            w.bits(8, colours.transfer_characteristics.into());
            w.bits(8, colours.matrix_coefficients.into());
        }
    }
    // chroma_loc_info_present_flag
    w.flag(false);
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
    w.ue((headers.level.vertical_range as u32 * 4).ilog2());
    w.ue(headers.reordered());
    // max_dec_frame_buffering
    w.ue(headers.kept);
    w.finish()
}

fn pps(settings: &Settings, headers: &Headers) -> Vec<u8> {
    let mut w = BitWriter::default();
    // pic_parameter_set_id, seq_parameter_set_id, entropy_coding_mode_flag and
    // bottom_field_pic_order_in_frame_present_flag
    w.ue(0).ue(0).flag(headers.has_cabac).flag(false);
    // num_slice_groups_minus1, number of references minus 1 for both lists
    w.ue(0).ue(headers.references - 1).ue(0);
    // weighted_pred_flag, weighted_bipred_idc: P slices have weights, and those of B
    // slices follow from the distances in time.
    match settings.profile {
        Profile::Baseline => w.flag(false).bits(2, 0),
        _ => w.flag(true).bits(2, 2),
    };
    // pic_init_qp_minus26, pic_init_qs_minus26, chroma_qp_index_offset
    w.se(INITIAL_QP - 26).se(0).se(0);
    // deblocking_filter_control_present_flag, constrained_intra_pred_flag and
    // redundant_pic_cnt_present_flag
    w.flag(false).flag(false).flag(false);
    if settings.profile == Profile::High {
        // transform_8x8_mode_flag, pic_scaling_matrix_present_flag
        w.flag(true).flag(settings.weighs_detail());
        if settings.weighs_detail() {
            let matrix = scaling_matrix();
            (matrix.lists_4x4.iter()).for_each(|list| write_scaling_list(&mut w, list));
            // The others are for 4:4:4.
            (matrix.lists_8x8[..2].iter()).for_each(|list| write_scaling_list(&mut w, list));
        }
        // second_chroma_qp_index_offset
        w.se(0);
    }
    w.finish()
}

fn write_scaling_list<const N: usize>(w: &mut BitWriter, list: &ScalingList<N>) {
    let ScalingList::Explicit(list) = list else {
        // pic_scaling_list_present_flag
        w.flag(false);
        return;
    };
    w.flag(true);
    let mut last = 8;
    for &value in list {
        // delta_scale
        w.se(i32::from(value) - last);
        last = value.into();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels() {
        let level = |width, height, rate| {
            let size = (usize::div_ceil(width, 16), usize::div_ceil(height, 16));
            Level::for_size(size, (rate, 1), None, Profile::High).map(|level| level.idc)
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

        let limited_in = |profile, bits_per_second, buffer| {
            let limit = MaxBitrate {
                bits_per_second,
                buffer,
            };
            Level::for_size((120, 68), (30, 1), Some(limit), profile).map(|level| level.idc)
        };
        let limited = |rate, buffer| limited_in(Profile::High, rate, buffer);
        assert_eq!(limited(25_000_000, 31_250_000), Some(40));
        assert_eq!(limited(25_000_001, 31_250_000), Some(41));
        assert_eq!(limited(1_000_000, 100_000_000), Some(50));
        assert_eq!(limited(u32::MAX, 1), None);
        for profile in [Profile::Baseline, Profile::Main] {
            let limited = |rate, buffer| limited_in(profile, rate, buffer);
            assert_eq!(limited(20_000_000, 25_000_000), Some(40));
            assert_eq!(limited(20_000_001, 25_000_000), Some(41));
            assert_eq!(limited(20_000_000, 25_000_001), Some(41));
        }
    }
}
