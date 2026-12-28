use std::collections::VecDeque;
use std::sync::Arc;

use crate::dpb::{Decoded, Dpb};
use crate::error::{Error, Result};
use crate::frame::Frame;
use crate::job::{HalfFrame, Job, Pool, Slice, Task};
use crate::nal::{self, AvcConfig, NalType, NalUnit};
use crate::picture::Picture;
use crate::pps::Pps;
use crate::recovery::Damage;
use crate::sample::MAX_BIT_DEPTH;
use crate::sei::{self, PictureTiming, RecoveryPoint, SeiMessage};
use crate::shared::{Publisher, SharedPicture};
use crate::slice::{SliceHeader, SliceType};
use crate::slice_context::SliceContext;
use crate::slice_groups::GroupMap;
use crate::sps::Sps;

/// How many messages to keep for the next picture. If none can be decoded, they
/// must not pile up forever.
const MAX_MESSAGES: usize = 256;

/// Decodes a sequence of NAL units into frames.
pub struct Decoder {
    pub(crate) sps: [Option<Arc<Sps>>; 32],
    pps: Vec<Option<Arc<Pps>>>,
    picture: Option<Picture>,
    /// Slices of that picture which wait for it to be complete, because it
    /// will be decoded on another thread.
    slices: Vec<Slice>,
    /// A frame that waits for its second field, and its parameters.
    half: Option<(HalfFrame, Arc<Sps>)>,
    pub(crate) dpb: Dpb,
    /// For the next picture.
    timestamp: Option<i64>,
    messages: Vec<SeiMessage>,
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
            half: None,
            dpb: Dpb::default(),
            timestamp: None,
            messages: Vec::new(),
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
            NalType::AccessUnitDelimiter | NalType::EndOfSequence | NalType::EndOfStream => {
                self.finish_picture();
                self.messages.clear();
                Ok(())
            }
            // So does this. Decoding can do without it if it is damaged.
            NalType::Sei => {
                self.finish_picture();
                self.messages.extend(sei::messages(&nal.rbsp));
                let excess = self.messages.len().saturating_sub(MAX_MESSAGES);
                self.messages.drain(..excess);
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
        self.messages.clear();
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
        self.half = None;
        self.dpb = Dpb::default();
        self.timestamp = None;
        self.messages.clear();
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
        self.close_frame();
        self.dpb.output_all();
        for picture in self.in_progress.drain(..) {
            picture.outcome();
        }
    }

    fn finish_picture(&mut self) {
        let Some(mut picture) = self.picture.take() else {
            return;
        };
        let sps = picture.sps.clone();
        let header = picture.first_header.clone();
        let order_count = picture.order_count;
        let timestamp = picture.timestamp;
        let timing = picture.timing;
        let messages = std::mem::take(&mut picture.messages);
        let number = picture.trust.number;
        let shared = picture.shared();
        let references = self.dpb.nearest(&header, order_count);
        let can_conceal = !references.is_empty();
        // The first field starts a frame, and the second one completes it.
        let half = self.half.take().map(|(half, _)| half);
        let is_first_field = header.field_pic_flag && half.is_none();
        let mut frame = half.as_ref().map(|half| half.frame.picture().clone());
        let mut next_half = None;
        if let (Some(parity), true) = (header.parity(), is_first_field) {
            let size = (shared.width, shared.height * 2);
            let joined = SharedPicture::new(size, shared.format, false, true);
            let half = HalfFrame {
                frame: Publisher::new(Arc::new(joined), Damage::within(number)),
                field: shared.clone(),
                parity,
            };
            frame = Some(half.frame.picture().clone());
            next_half = Some((half, sps.clone()));
        }
        let latest = match is_first_field {
            true => shared.clone(),
            false => frame.clone().unwrap_or_else(|| shared.clone()),
        };
        let job = Job {
            picture,
            slices: std::mem::take(&mut self.slices),
            references,
            frame: half,
        };
        self.run(Task::Decode(Box::new(job)), latest);
        // If nothing was decoded and there is nothing to conceal that with,
        // the picture is all grey.
        let macroblocks = shared.width * shared.height / 256;
        let show = can_conceal || shared.outcome().missing_macroblocks < macroblocks;
        let decoded = Decoded {
            field: frame.is_some().then(|| shared.clone()),
            frame: frame.unwrap_or(shared),
            show,
            timestamp,
            timing,
            messages,
            number,
        };
        self.dpb.finish_picture(&sps, &header, order_count, decoded);
        self.half = next_half;
    }

    /// Completes a frame whose second field did not come.
    fn close_frame(&mut self) {
        if let Some((half, sps)) = self.half.take() {
            let frame = half.frame.picture().clone();
            self.run(Task::Complete(half), frame);
            self.dpb.close_frame(&sps);
        }
    }

    /// Runs a task, on another thread if there are any. `result` is the
    /// picture that is complete at the end of it.
    fn run(&mut self, task: Task, result: Arc<SharedPicture>) {
        let Some(pool) = &self.pool else {
            return task.run();
        };
        while self.in_progress.len() >= pool.size() {
            if let Some(oldest) = self.in_progress.pop_front() {
                oldest.outcome();
            }
        }
        self.in_progress.push_back(result);
        pool.submit(task);
    }

    fn slice(&mut self, nal: NalUnit) -> Result<()> {
        let pps_id = SliceHeader::peek_pps_id(&nal.rbsp)?;
        let pps = self.pps[usize::from(pps_id)]
            .clone()
            .ok_or(Error::MissingParameterSet)?;
        let sps = self.sps[usize::from(pps.seq_parameter_set_id)]
            .clone()
            .ok_or(Error::MissingParameterSet)?;
        check_supported(&sps)?;
        let (header, reader) = SliceHeader::parse(&nal, &sps, &pps)?;
        let start = reader.position();
        if let Some(picture) = &self.picture {
            let first = &picture.first_header;
            // The copy of an IDR picture does not have to be one. It is no use
            // then, because the references are not the same.
            let is_other_kind = header.idr != first.idr || !Arc::ptr_eq(&sps, &picture.sps);
            if header.redundant_pic_cnt > 0 && is_other_kind {
                return Ok(());
            }
            if !first.same_picture(&header) {
                self.finish_picture();
            }
        }
        if matches!(header.slice_type, SliceType::Sp | SliceType::Si) {
            return Err(Error::Unsupported("SP and SI slices"));
        }
        if self.picture.is_none() && !self.dpb.completes_frame(&sps, &header) {
            self.close_frame();
        }
        let picture = self.picture.get_or_insert_with(|| {
            let messages = std::mem::take(&mut self.messages);
            let recovery = messages.iter().rev().find_map(RecoveryPoint::read);
            let started = self.dpb.start_picture(&sps, &header, recovery);
            let in_chunks = self.pool.is_some();
            let mut picture = Picture::new(sps.clone(), header.clone(), started, in_chunks);
            picture.timestamp = self.timestamp;
            picture.timing = sps.vui.as_ref().and_then(|vui| {
                let mut latest = messages.iter().rev();
                latest.find_map(|message| PictureTiming::read(message, vui))
            });
            picture.messages = messages;
            picture
        });
        // Without threads, all that comes before a copy is decoded already.
        if self.pool.is_none() && header.redundant_pic_cnt > 0 && !picture.needs_copy(&header) {
            return Ok(());
        }
        let groups = match &pps.slice_groups {
            Some(groups) => Some(GroupMap::new(&sps, groups, &header)?),
            None => None,
        };
        let order_count = picture.order_count;
        let references = self.dpb.reference_lists(&sps, &header, order_count);
        let context = SliceContext::new(&sps, &pps, &header, references, order_count);
        let field_contexts = picture
            .has_pairs
            .then(|| Box::new(context.for_fields(order_count)));
        let slice = Slice {
            header,
            pps,
            context,
            field_contexts,
            groups,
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

/// Whether the decoder has every feature the parameter set asks for.
fn check_supported(sps: &Sps) -> Result<()> {
    let missing = [
        (
            sps.separate_colour_plane_flag,
            "separately coded colour planes",
        ),
        (
            sps.bit_depth_luma.max(sps.bit_depth_chroma) > MAX_BIT_DEPTH,
            "more than 10 bits per sample",
        ),
    ];
    match missing.iter().find(|(present, _)| *present) {
        Some((_, feature)) => Err(Error::Unsupported(feature)),
        None => Ok(()),
    }
}
