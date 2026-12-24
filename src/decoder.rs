use std::collections::VecDeque;
use std::sync::Arc;

use crate::dpb::Dpb;
use crate::error::{Error, Result};
use crate::frame::Frame;
use crate::job::{Job, Pool, Slice};
use crate::nal::{self, AvcConfig, NalType, NalUnit};
use crate::picture::Picture;
use crate::pps::Pps;
use crate::sample::MAX_BIT_DEPTH;
use crate::shared::SharedPicture;
use crate::slice::{SliceHeader, SliceType};
use crate::slice_context::SliceContext;
use crate::sps::Sps;

/// Decodes a sequence of NAL units into frames.
pub struct Decoder {
    pub(crate) sps: [Option<Arc<Sps>>; 32],
    pps: Vec<Option<Arc<Pps>>>,
    picture: Option<Picture>,
    /// Slices of that picture which wait for it to be complete, because it
    /// will be decoded on another thread.
    slices: Vec<Slice>,
    pub(crate) dpb: Dpb,
    /// For the next picture.
    timestamp: Option<i64>,
    /// Bytes of the length before each NAL unit of a sample.
    length_size: usize,
    pool: Option<Pool>,
    /// The latest pictures that went to the pool.
    in_progress: VecDeque<Arc<SharedPicture>>,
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
            slices: Vec::new(),
            dpb: Dpb::default(),
            timestamp: None,
            length_size: 4,
            pool: None,
            in_progress: VecDeque::new(),
        }
    }

    /// A decoder that uses `count` more threads, to decode that many pictures
    /// at once. The frames are the same as without them, but there are
    /// differences on the way:
    ///
    /// - [`Decoder::next_frame`] returns a frame some NAL units later.
    /// - [`Decoder::decode_nal`] does not report errors in the macroblocks of
    ///   a slice, because they are found later. [`Frame::is_damaged`] tells
    ///   about them.
    ///
    /// With a count of 0 this is the same as [`Decoder::new`].
    pub fn with_threads(count: usize) -> Decoder {
        Decoder {
            pool: (count > 0).then(|| Pool::new(count)),
            ..Decoder::new()
        }
    }

    /// Decodes one NAL unit, given without its start code.
    ///
    /// An error concerns this NAL unit only: the decoder can go on with the
    /// next one. Macroblocks lost that way are concealed and counted in the
    /// frame.
    pub fn decode_nal(&mut self, data: &[u8]) -> Result<()> {
        let nal = NalUnit::parse(data)?;
        match nal.kind {
            NalType::Slice | NalType::IdrSlice => self.slice(nal),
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

    /// Prepares for video from an MP4 or MKV file. `config` is the
    /// `AVCDecoderConfigurationRecord` of its track: the contents of the `avcC`
    /// box or of `CodecPrivate`.
    pub fn configure(&mut self, config: &[u8]) -> Result<()> {
        let config = AvcConfig::parse(config)?;
        self.length_size = config.length_size;
        let mut result = Ok(());
        for unit in config.parameter_sets {
            result = result.and(self.decode_nal(unit));
        }
        result
    }

    /// Decodes a whole picture as an MP4 or MKV file stores it, after
    /// [`Decoder::configure`]. Its frame gets the timestamp, in any unit.
    ///
    /// An error concerns a part of the picture only, and decoding can go on
    /// with the next one. If there are several, this returns the first.
    pub fn decode_sample(&mut self, data: &[u8], timestamp: Option<i64>) -> Result<()> {
        self.finish_picture();
        self.set_timestamp(timestamp);
        let mut result = Ok(());
        for unit in nal::length_prefixed_units(data, self.length_size) {
            result = result.and(self.decode_nal(unit));
        }
        // Nothing more of this picture will come.
        self.finish_picture();
        result
    }

    /// Sets what [`Frame::timestamp`] returns for the pictures that start from
    /// now on, in any unit.
    pub fn set_timestamp(&mut self, timestamp: Option<i64>) {
        self.timestamp = timestamp;
    }

    /// Forgets all pictures, to go on at another place in the video. Frames
    /// that were not taken yet are lost. Parameter sets stay.
    pub fn reset(&mut self) {
        self.picture = None;
        self.slices.clear();
        self.dpb = Dpb::default();
        self.timestamp = None;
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
        for picture in self.in_progress.drain(..) {
            picture.outcome();
        }
    }

    fn finish_picture(&mut self) {
        let Some(picture) = self.picture.take() else {
            return;
        };
        let sps = picture.sps.clone();
        let header = picture.first_header.clone();
        let order_count = picture.order_count;
        let timestamp = picture.timestamp;
        let shared = picture.shared();
        let references: Vec<_> = self
            .dpb
            .nearest(&header, order_count)
            .into_iter()
            .cloned()
            .collect();
        let can_conceal = !references.is_empty();
        let job = Job {
            picture,
            slices: std::mem::take(&mut self.slices),
            references,
        };
        if let Some(pool) = &self.pool {
            while self.in_progress.len() >= pool.size() {
                if let Some(oldest) = self.in_progress.pop_front() {
                    oldest.outcome();
                }
            }
            self.in_progress.push_back(shared.clone());
            pool.submit(job);
        } else {
            job.run();
        }
        // If nothing was decoded and there is nothing to conceal that with,
        // the picture is all grey.
        let macroblocks = shared.width * shared.height / 256;
        let show = can_conceal || shared.outcome().missing_macroblocks < macroblocks;
        self.dpb
            .finish_picture(&sps, &header, order_count, shared, show, timestamp);
    }

    fn slice(&mut self, nal: NalUnit) -> Result<()> {
        let pps_id = SliceHeader::peek_pps_id(&nal.rbsp)?;
        let pps = self.pps[usize::from(pps_id)]
            .clone()
            .ok_or(Error::MissingParameterSet)?;
        let sps = self.sps[usize::from(pps.seq_parameter_set_id)]
            .clone()
            .ok_or(Error::MissingParameterSet)?;
        check_supported(&sps, &pps)?;
        let (header, reader) = SliceHeader::parse(&nal, &sps, &pps)?;
        let start = reader.position();
        if header.redundant_pic_cnt > 0 {
            // A spare copy of a slice of the primary picture.
            return Ok(());
        }

        if let Some(picture) = &self.picture {
            if !picture.first_header.same_picture(&header) {
                self.finish_picture();
            }
        }
        if matches!(header.slice_type, SliceType::Sp | SliceType::Si) {
            return Err(Error::Unsupported("SP and SI slices"));
        }
        let picture = self.picture.get_or_insert_with(|| {
            let order_count = self.dpb.start_picture(&sps, &header);
            Picture::new(
                sps.clone(),
                header.clone(),
                order_count,
                self.pool.is_some(),
                self.timestamp,
            )
        });
        let poc = picture.order_count.frame();
        let references = self.dpb.reference_lists(&sps, &header, picture.order_count);
        let context = SliceContext::new(&sps, &pps, &header, references, poc);
        let slice = Slice {
            header,
            pps,
            context,
            rbsp: nal.rbsp,
            start,
        };
        if self.pool.is_none() {
            return slice.decode(picture);
        }
        self.slices.push(slice);
        Ok(())
    }
}

/// Whether the decoder has every feature the parameter sets ask for.
fn check_supported(sps: &Sps, pps: &Pps) -> Result<()> {
    let missing = [
        (!sps.frame_mbs_only_flag, "interlaced video"),
        (sps.chroma_format_idc > 1, "chroma formats besides 4:2:0"),
        (
            sps.bit_depth_luma.max(sps.bit_depth_chroma) > MAX_BIT_DEPTH,
            "more than 10 bits per sample",
        ),
        (
            sps.qpprime_y_zero_transform_bypass_flag,
            "lossless transform bypass",
        ),
        (pps.slice_groups.is_some(), "slice groups"),
    ];
    match missing.iter().find(|(present, _)| *present) {
        Some((_, feature)) => Err(Error::Unsupported(feature)),
        None => Ok(()),
    }
}
