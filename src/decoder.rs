use std::sync::Arc;

use crate::dpb::Dpb;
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
    pub(crate) dpb: Dpb,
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
            dpb: Dpb::default(),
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

    /// Takes the next frame in output order.
    ///
    /// A frame can come once the first NAL unit after it has arrived. It may
    /// have to wait for frames that are shown before it but come later in the
    /// stream. [`Decoder::flush`] makes the last ones available.
    pub fn next_frame(&mut self) -> Option<Frame> {
        self.dpb.next_frame()
    }

    /// Finishes the last picture and outputs all frames, at the end of the
    /// stream.
    pub fn flush(&mut self) {
        self.finish_picture();
        self.dpb.output_all();
    }

    fn finish_picture(&mut self) {
        if let Some(picture) = self.picture.take() {
            let sps = picture.sps.clone();
            let header = picture.first_header.clone();
            let order_count = picture.order_count;
            // A picture of which nothing was decoded would be all grey.
            let show = picture.macroblocks.iter().any(|mb| mb.slice.is_some());
            let frame = picture.finish();
            self.dpb
                .finish_picture(&sps, &header, order_count, frame, show);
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
        match header.slice_type {
            SliceType::I => {}
            SliceType::P if pps.weighted_pred_flag => {
                return Err(Error::Unsupported("weighted prediction"));
            }
            SliceType::P => {}
            _ => return Err(Error::Unsupported("B, SP and SI slices")),
        }
        let picture = self.picture.get_or_insert_with(|| {
            let order_count = self.dpb.start_picture(&sps, &header);
            Picture::new(sps.clone(), header.clone(), order_count)
        });
        let references = match header.slice_type {
            SliceType::I => Vec::new(),
            _ => self.dpb.list_0(&sps, &header),
        };
        macroblock::decode_slice(picture, &header, &pps, &references, reader)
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
