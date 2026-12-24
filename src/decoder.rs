use std::collections::VecDeque;
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::frame::Frame;
use crate::macroblock;
use crate::nal::{NalType, NalUnit};
use crate::picture::Picture;
use crate::pps::Pps;
use crate::slice::{SliceHeader, SliceType};
use crate::sps::Sps;

/// Decodes a sequence of NAL units into frames.
pub struct Decoder {
    sps: [Option<Arc<Sps>>; 32],
    pps: Vec<Option<Arc<Pps>>>,
    picture: Option<Picture>,
    frames: VecDeque<Frame>,
}

impl Default for Decoder {
    fn default() -> Self {
        Decoder::new()
    }
}

impl Decoder {
    /// A decoder that waits for its first parameter sets.
    pub fn new() -> Decoder {
        Decoder {
            sps: [const { None }; 32],
            pps: vec![None; 256],
            picture: None,
            frames: VecDeque::new(),
        }
    }

    /// Decodes one NAL unit, given without its start code.
    ///
    /// An error concerns this NAL unit only: the decoder can go on with the
    /// next one. Macroblocks lost that way are counted in the frame.
    pub fn decode_nal(&mut self, data: &[u8]) -> Result<()> {
        let nal = NalUnit::parse(data)?;
        match nal.kind {
            NalType::Slice | NalType::IdrSlice => self.slice(&nal),
            NalType::DataPartition => Err(Error::Unsupported("data partitioning")),
            NalType::Sps => {
                self.finish_picture();
                let sps = Sps::parse(&nal.rbsp)?;
                let id = usize::from(sps.seq_parameter_set_id);
                self.sps[id] = Some(Arc::new(sps));
                Ok(())
            }
            NalType::Pps => {
                self.finish_picture();
                let pps = Pps::parse(&nal.rbsp, |sps_id| {
                    let sps = self.sps[usize::from(sps_id)].as_ref();
                    sps.map_or(1, |sps| sps.chroma_format_idc)
                })?;
                let id = usize::from(pps.pic_parameter_set_id);
                self.pps[id] = Some(Arc::new(pps));
                Ok(())
            }
            // These start a new access unit (clause 7.4.1.2.3).
            NalType::AccessUnitDelimiter
            | NalType::Sei
            | NalType::EndOfSequence
            | NalType::EndOfStream => {
                self.finish_picture();
                Ok(())
            }
            NalType::Filler | NalType::Other(_) => Ok(()),
        }
    }

    /// Takes the next finished frame. A frame is finished when the first NAL
    /// unit after it arrives, or when [`Decoder::flush`] is called.
    pub fn next_frame(&mut self) -> Option<Frame> {
        self.frames.pop_front()
    }

    /// Finishes the last picture at the end of the stream.
    pub fn flush(&mut self) {
        self.finish_picture();
    }

    fn finish_picture(&mut self) {
        if let Some(picture) = self.picture.take() {
            self.frames.push_back(picture.finish());
        }
    }

    fn slice(&mut self, nal: &NalUnit) -> Result<()> {
        let pps_id = SliceHeader::peek_pps_id(&nal.rbsp)?;
        let pps = self.pps[usize::from(pps_id)]
            .clone()
            .ok_or(Error::MissingParameterSet)?;
        let sps = self.sps[usize::from(pps.seq_parameter_set_id)]
            .clone()
            .ok_or(Error::MissingParameterSet)?;
        check_supported(&sps, &pps)?;
        let (header, reader) = SliceHeader::parse(nal, &sps, &pps)?;
        if header.redundant_pic_cnt > 0 {
            // A spare copy of a slice of the primary picture.
            return Ok(());
        }

        if let Some(picture) = &self.picture {
            if !picture.first_header.same_picture(&header) {
                self.finish_picture();
            }
        }
        if header.slice_type != SliceType::I {
            return Err(Error::Unsupported("P, B, SP and SI slices"));
        }
        let picture = self
            .picture
            .get_or_insert_with(|| Picture::new(sps, header.clone()));
        macroblock::decode_slice(picture, &header, &pps, reader)
    }
}

/// Whether the decoder has every feature the parameter sets ask for.
fn check_supported(sps: &Sps, pps: &Pps) -> Result<()> {
    let missing = [
        (!sps.frame_mbs_only_flag, "interlaced video"),
        (sps.chroma_array_type() != 1, "chroma formats besides 4:2:0"),
        (
            sps.bit_depth_luma != 8 || sps.bit_depth_chroma != 8,
            "more than 8 bits per sample",
        ),
        (
            sps.qpprime_y_zero_transform_bypass_flag,
            "lossless transform bypass",
        ),
        (
            sps.scaling_matrix.is_some() || pps.scaling_matrix.is_some(),
            "scaling matrices",
        ),
        (pps.entropy_coding_mode_flag, "CABAC"),
        (pps.transform_8x8_mode_flag, "8x8 transform"),
        (pps.slice_groups.is_some(), "slice groups"),
    ];
    match missing.iter().find(|(present, _)| *present) {
        Some((_, feature)) => Err(Error::Unsupported(feature)),
        None => Ok(()),
    }
}
