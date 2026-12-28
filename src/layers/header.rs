//! What the headers of SVC streams have in addition (clause G.7.3).

use crate::bits::BitReader;
use crate::error::{Error, Result};
use crate::nal::{LayerHeader, NalType, NalUnit};

/// `seq_parameter_set_svc_extension()`.
#[derive(Debug, Clone)]
pub(crate) struct LayerSps {
    inter_layer_deblocking_filter_control_present_flag: bool,
    extended_spatial_scalability_idc: u8,
    /// `chroma_phase_x_plus1_flag` and `chroma_phase_y_plus1`.
    pub chroma_phase: [u8; 2],
    /// The same for the layer it is predicted from.
    seq_ref_layer_chroma_phase: [u8; 2],
    seq_scaled_ref_layer_offsets: Offsets,
    seq_tcoeff_level_prediction_flag: bool,
    adaptive_tcoeff_level_prediction_flag: bool,
    slice_header_restriction_flag: bool,
}

/// How far the area predicted from a lower layer is from each side of the
/// picture, in the units of the syntax elements.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Offsets {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl Offsets {
    fn read(r: &mut BitReader) -> Result<Offsets> {
        let mut next = || r.se_range(-32768, 32767, "scaled_ref_layer_offset");
        Ok(Offsets {
            left: next()?,
            top: next()?,
            right: next()?,
            bottom: next()?,
        })
    }
}

fn read_chroma_phase(r: &mut BitReader) -> Result<[u8; 2]> {
    let phase = [r.bits(1)? as u8, r.bits(2)? as u8];
    match phase[1] {
        3 => Err(Error::Invalid("chroma_phase_y_plus1")),
        _ => Ok(phase),
    }
}

impl LayerSps {
    /// Reads what follows the parameters that all streams have. Those are for
    /// 4:2:0.
    pub fn read(r: &mut BitReader) -> Result<LayerSps> {
        let inter_layer_deblocking_filter_control_present_flag = r.flag()?;
        let extended_spatial_scalability_idc = r.bits(2)? as u8;
        let chroma_phase = read_chroma_phase(r)?;
        let mut seq_ref_layer_chroma_phase = chroma_phase;
        let mut seq_scaled_ref_layer_offsets = Offsets::default();
        if extended_spatial_scalability_idc == 1 {
            seq_ref_layer_chroma_phase = read_chroma_phase(r)?;
            seq_scaled_ref_layer_offsets = Offsets::read(r)?;
        }
        let seq_tcoeff_level_prediction_flag = r.flag()?;
        Ok(LayerSps {
            inter_layer_deblocking_filter_control_present_flag,
            extended_spatial_scalability_idc,
            chroma_phase,
            seq_ref_layer_chroma_phase,
            seq_scaled_ref_layer_offsets,
            seq_tcoeff_level_prediction_flag,
            adaptive_tcoeff_level_prediction_flag: seq_tcoeff_level_prediction_flag && r.flag()?,
            slice_header_restriction_flag: r.flag()?,
        })
    }
}

/// Whether macroblocks use some kind of prediction from the lower layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Choice {
    /// All of them do or none of them.
    Default(bool),
    /// Each has a flag for it.
    Adaptive,
}

impl Choice {
    fn read(r: &mut BitReader) -> Result<Choice> {
        Ok(match r.flag()? {
            true => Choice::Adaptive,
            false => Choice::Default(r.flag()?),
        })
    }
}

/// One `memory_management_base_control_operation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BaseOperation {
    /// Operation 1.
    UnmarkShortTerm { difference_of_base_pic_nums: u32 },
    /// Operation 2.
    UnmarkLongTerm { long_term_base_pic_num: u32 },
}

/// The parts of the slice header that say how a picture is predicted from a
/// lower layer.
#[derive(Debug, Clone)]
pub(crate) struct InterLayer {
    /// `ref_layer_dq_id`, or `None` if that is the layer right below.
    pub ref_layer_dq_id: Option<u8>,
    pub disable_deblocking_filter_idc: u8,
    /// Like `FilterOffsetA` and `FilterOffsetB`.
    pub filter_offsets: [i8; 2],
    pub constrained_intra_resampling_flag: bool,
    /// Like [`LayerSps::chroma_phase`], for the layer it is predicted from.
    pub chroma_phase: [u8; 2],
    pub offsets: Offsets,
}

/// What slices of the higher layers have in their header beside the usual, and
/// what comes with those of the lowest layer in a unit of its own.
#[derive(Debug, Clone)]
pub(crate) struct LayerSlice {
    pub header: LayerHeader,
    sps: LayerSps,
    pub base_pred_weight_table_flag: bool,
    pub store_ref_base_pic_flag: bool,
    /// Empty for a sliding window.
    pub base_operations: Vec<BaseOperation>,
    /// `None` with `no_inter_layer_pred_flag`.
    pub inter_layer: Option<InterLayer>,
    /// `num_mbs_in_slice_minus1 + 1` if there is no slice data.
    pub skipped_macroblocks: Option<u32>,
    pub base_mode: Choice,
    pub motion_prediction: Choice,
    pub residual_prediction: Choice,
    pub tcoeff_level_prediction_flag: bool,
    /// The range of levels in each block, from 0 to 15. It is empty if the
    /// end comes first.
    pub scan_idx_start: u8,
    pub scan_idx_end: u8,
}

impl LayerSlice {
    /// One without any choices.
    pub fn new(header: LayerHeader, sps: &LayerSps) -> LayerSlice {
        LayerSlice {
            header,
            sps: sps.clone(),
            base_pred_weight_table_flag: false,
            store_ref_base_pic_flag: false,
            base_operations: Vec::new(),
            inter_layer: None,
            skipped_macroblocks: None,
            base_mode: Choice::Default(false),
            motion_prediction: Choice::Default(false),
            residual_prediction: Choice::Default(false),
            tcoeff_level_prediction_flag: false,
            scan_idx_start: 0,
            scan_idx_end: 15,
        }
    }

    /// For a slice of the lowest layer, given the contents of the unit before
    /// it (clause G.7.3.2.12.1).
    pub fn of_lowest(nal: &NalUnit, prefix: Option<&NalUnit>) -> Result<LayerSlice> {
        let header = LayerHeader {
            idr: nal.kind == NalType::IdrSlice,
            no_inter_layer_pred_flag: true,
            dependency_id: 0,
            quality_id: 0,
            ..prefix.and_then(|prefix| prefix.layer).unwrap_or_default()
        };
        let sps = LayerSps {
            inter_layer_deblocking_filter_control_present_flag: false,
            extended_spatial_scalability_idc: 0,
            chroma_phase: [1, 1],
            seq_ref_layer_chroma_phase: [1, 1],
            seq_scaled_ref_layer_offsets: Offsets::default(),
            seq_tcoeff_level_prediction_flag: false,
            adaptive_tcoeff_level_prediction_flag: false,
            slice_header_restriction_flag: false,
        };
        let mut slice = LayerSlice::new(header, &sps);
        if let Some(prefix) = prefix.filter(|prefix| prefix.ref_idc != 0) {
            slice.read_base_marking(&mut BitReader::new(&prefix.rbsp))?;
        }
        Ok(slice)
    }

    /// Whether explicit weights are those of the lower layer.
    pub fn read_weight_flag(&mut self, r: &mut BitReader) -> Result<()> {
        if !self.header.no_inter_layer_pred_flag {
            self.base_pred_weight_table_flag = r.flag()?;
        }
        Ok(())
    }

    /// `store_ref_base_pic_flag` and `dec_ref_base_pic_marking()`.
    pub fn read_base_marking(&mut self, r: &mut BitReader) -> Result<()> {
        /// There are at most 32 fields to unmark.
        const MAX_OPERATIONS: usize = 32;

        if self.sps.slice_header_restriction_flag {
            return Ok(());
        }
        self.store_ref_base_pic_flag = r.flag()?;
        let has_marking = self.header.use_ref_base_pic_flag || self.store_ref_base_pic_flag;
        if self.header.idr || !has_marking || !r.flag()? {
            return Ok(());
        }
        loop {
            let operation = r.ue_max(2, "memory_management_base_control_operation")?;
            self.base_operations.push(match operation {
                0 => return Ok(()),
                1 => BaseOperation::UnmarkShortTerm {
                    difference_of_base_pic_nums: r.ue()?.saturating_add(1),
                },
                _ => BaseOperation::UnmarkLongTerm {
                    long_term_base_pic_num: r.ue()?,
                },
            });
            if self.base_operations.len() > MAX_OPERATIONS {
                return Err(Error::Invalid("dec_ref_base_pic_marking"));
            }
        }
    }

    /// Reads the end of the slice header.
    pub fn read(&mut self, r: &mut BitReader) -> Result<()> {
        if !self.header.no_inter_layer_pred_flag {
            self.inter_layer = Some(self.read_inter_layer(r)?);
            self.tcoeff_level_prediction_flag = self.sps.seq_tcoeff_level_prediction_flag;
            if r.flag()? {
                let count = r.ue()?.saturating_add(1);
                self.skipped_macroblocks = Some(count);
                self.base_mode = Choice::Default(true);
                self.residual_prediction = Choice::Default(true);
            } else {
                self.base_mode = Choice::read(r)?;
                if self.base_mode != Choice::Default(true) {
                    self.motion_prediction = Choice::read(r)?;
                }
                self.residual_prediction = Choice::read(r)?;
            }
            if self.sps.adaptive_tcoeff_level_prediction_flag {
                self.tcoeff_level_prediction_flag = r.flag()?;
            }
        }
        if !self.sps.slice_header_restriction_flag && self.skipped_macroblocks.is_none() {
            self.scan_idx_start = r.bits(4)? as u8;
            self.scan_idx_end = r.bits(4)? as u8;
        }
        Ok(())
    }

    fn read_inter_layer(&self, r: &mut BitReader) -> Result<InterLayer> {
        let sps = &self.sps;
        let mut inter_layer = InterLayer {
            ref_layer_dq_id: None,
            disable_deblocking_filter_idc: 0,
            filter_offsets: [0; 2],
            constrained_intra_resampling_flag: false,
            chroma_phase: sps.chroma_phase,
            offsets: Offsets::default(),
        };
        if self.header.quality_id > 0 {
            return Ok(inter_layer);
        }
        let below = u32::from(self.header.number()).checked_sub(1);
        let below = below.ok_or(Error::Invalid("no_inter_layer_pred_flag"))?;
        inter_layer.ref_layer_dq_id = Some(r.ue_max(below, "ref_layer_dq_id")? as u8);
        if sps.inter_layer_deblocking_filter_control_present_flag {
            let what = "disable_inter_layer_deblocking_filter_idc";
            inter_layer.disable_deblocking_filter_idc = r.ue_max(6, what)? as u8;
            if inter_layer.disable_deblocking_filter_idc != 1 {
                inter_layer.filter_offsets = [
                    2 * r.se_range(-6, 6, "inter_layer_slice_alpha_c0_offset_div2")? as i8,
                    2 * r.se_range(-6, 6, "inter_layer_slice_beta_offset_div2")? as i8,
                ];
            }
        }
        inter_layer.constrained_intra_resampling_flag = r.flag()?;
        inter_layer.chroma_phase = sps.seq_ref_layer_chroma_phase;
        inter_layer.offsets = sps.seq_scaled_ref_layer_offsets;
        if self.has_own_offsets() {
            inter_layer.chroma_phase = read_chroma_phase(r)?;
            inter_layer.offsets = Offsets::read(r)?;
        }
        Ok(inter_layer)
    }

    /// Whether the area can change from picture to picture.
    pub fn has_own_offsets(&self) -> bool {
        self.sps.extended_spatial_scalability_idc == 2
    }

    /// The offsets of [`InterLayer`], also if nothing is predicted from a lower
    /// layer.
    pub fn offsets(&self) -> Offsets {
        let own = self
            .inter_layer
            .as_ref()
            .map(|inter_layer| inter_layer.offsets);
        own.unwrap_or(self.sps.seq_scaled_ref_layer_offsets)
    }

    /// See [`LayerSps::chroma_phase`].
    pub fn chroma_phase(&self) -> [u8; 2] {
        self.sps.chroma_phase
    }
}
