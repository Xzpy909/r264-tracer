use std::collections::VecDeque;
use std::sync::Arc;

use crate::dpb::{Decoded, Dpb, OrderCount, OtherViews};
use crate::error::{Error, Result};
use crate::frame::Frame;
use crate::job::{HalfFrame, Job, Pool, Slice, Task};
use crate::nal::{self, AvcConfig, NalType, NalUnit, ViewHeader};
use crate::picture::Picture;
use crate::pps::Pps;
use crate::recovery::Damage;
use crate::sei::{self, PictureTiming, RecoveryPoint, SeiMessage};
use crate::shared::{Publisher, SharedPicture};
use crate::slice::{SliceHeader, SliceType};
use crate::slice_context::SliceContext;
use crate::slice_groups::GroupMap;
use crate::sps::Sps;
use crate::views::{MAX_VIEWS, SubsetSps, Views};

/// How many messages to keep for the next picture. If none can be decoded, they
/// must not pile up forever.
const MAX_MESSAGES: usize = 256;

/// Decodes a sequence of NAL units into frames.
pub struct Decoder {
    pub(crate) sps: [Option<Arc<Sps>>; 32],
    /// Those for other views have numbers of their own.
    subset_sps: [Option<SubsetSps>; 32],
    pps: Vec<Option<Arc<Pps>>>,
    /// In decoding order. Those after the first one come with their first
    /// slice.
    views: Vec<ViewDecoder>,
    /// The one that the last slice was for.
    current: usize,
    decodes_all_views: bool,
    /// From the unit before a slice of the first view.
    prefix: Option<ViewHeader>,
    /// The recovery point of the current pictures.
    recovery: Option<RecoveryPoint>,
    /// For the next picture.
    timestamp: Option<i64>,
    messages: Vec<SeiMessage>,
    /// Bytes of the length before each NAL unit of a sample.
    length_size: usize,
    pool: Option<Pool>,
    /// The latest pictures that went to the pool.
    in_progress: VecDeque<Arc<SharedPicture>>,
}

/// What there is of each view.
#[derive(Default)]
struct ViewDecoder {
    picture: Option<Picture>,
    /// Slices of that picture which wait for it to be complete, because it
    /// will be decoded on another thread.
    slices: Vec<Slice>,
    /// The picture once it has all its slices. It goes into the buffer when
    /// those of the other views are there too.
    finished: Option<Finished>,
    /// A frame that waits for its second field, and its parameters.
    half: Option<(HalfFrame, Arc<Sps>)>,
    dpb: Dpb,
}

struct Finished {
    sps: Arc<Sps>,
    header: SliceHeader,
    order_count: OrderCount,
    decoded: Decoded,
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
            subset_sps: [const { None }; 32],
            pps: vec![None; 256],
            views: vec![ViewDecoder::default()],
            current: 0,
            decodes_all_views: false,
            prefix: None,
            recovery: None,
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

    /// Whether to decode all views of 3D video (MVC), and not only the first
    /// one. That is off at the start, because it takes twice the time for two
    /// views. [`Frame::views`] has the others.
    ///
    /// Frames come a little later with this, when the next one starts.
    pub fn decode_all_views(&mut self, all: bool) {
        self.finish_picture();
        for view in 1..self.views.len() {
            self.close_frame(view);
        }
        self.views.truncate(1);
        self.current = 0;
        self.decodes_all_views = all;
    }

    /// Decodes one NAL unit, given without its start code.
    ///
    /// An error concerns this NAL unit only: the decoder can go on with the
    /// next one. Macroblocks lost that way are concealed and counted in the
    /// frame.
    pub fn decode_nal(&mut self, data: &[u8]) -> Result<()> {
        let mut nal = NalUnit::parse(data)?;
        let prefix = self.prefix.take();
        match nal.kind {
            NalType::Slice | NalType::IdrSlice => {
                nal.view = prefix;
                self.slice(nal)
            }
            NalType::ViewSlice if self.decodes_all_views => self.slice(nal),
            NalType::Prefix if self.decodes_all_views => {
                self.prefix = nal.view;
                Ok(())
            }
            NalType::SubsetSps if self.decodes_all_views => {
                self.decode_picture();
                let sps = SubsetSps::parse(&nal.rbsp)?;
                let id = usize::from(sps.sps.seq_parameter_set_id);
                self.subset_sps[id] = Some(sps);
                Ok(())
            }
            NalType::DataPartition => Err(Error::Unsupported("data partitioning")),
            NalType::Sps => {
                self.finish_before_parameters();
                let sps = Sps::parse(&nal.rbsp)?;
                let id = usize::from(sps.seq_parameter_set_id);
                self.sps[id] = Some(Arc::new(sps));
                Ok(())
            }
            NalType::Pps => {
                self.finish_before_parameters();
                let pps = Pps::parse(&nal.rbsp, |sps_id| {
                    let id = usize::from(sps_id);
                    let subset = self.subset_sps[id].as_ref().map(|subset| &subset.sps);
                    let sps = self.sps[id].as_ref().or(subset);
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
            NalType::Filler
            | NalType::Prefix
            | NalType::SubsetSps
            | NalType::ViewSlice
            | NalType::Other(_) => Ok(()),
        }
    }

    /// Prepares for video from an MP4 or MKV file. `config` is the
    /// `AVCDecoderConfigurationRecord` of its track: the contents of the `avcC`
    /// box or of `CodecPrivate`. Files with 3D video have another one for the
    /// other views, in the `mvcC` box, which can be given to this after the first
    /// one.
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
        self.views.clear();
        self.views.push(ViewDecoder::default());
        self.current = 0;
        self.prefix = None;
        self.timestamp = None;
        self.messages.clear();
    }

    /// Takes the next frame in output order.
    ///
    /// A frame can come once the first NAL unit after it has arrived. It may
    /// have to wait for frames that are shown before it but come later in the
    /// stream. [`Decoder::flush`] makes the last ones available.
    pub fn next_frame(&mut self) -> Option<Frame> {
        self.views[0].dpb.next_frame()
    }

    /// Finishes the last picture and outputs all frames, at the end of the
    /// stream.
    pub fn flush(&mut self) {
        self.finish_picture();
        for view in 0..self.views.len() {
            self.close_frame(view);
        }
        self.views[0].dpb.output_all();
        for picture in self.in_progress.drain(..) {
            picture.outcome();
        }
    }

    /// Parameter sets can come between the views of a moment, but otherwise they
    /// are a sign that the last one is over.
    fn finish_before_parameters(&mut self) {
        match self.decodes_all_views {
            true => self.decode_picture(),
            false => self.finish_picture(),
        }
    }

    /// Finishes the pictures of all views of the current moment.
    fn finish_picture(&mut self) {
        self.decode_picture();
        let mut frames = Vec::new();
        // The first view takes the frames of the others.
        for (place, view) in self.views.iter_mut().enumerate().rev() {
            let Some(finished) = view.finished.take() else {
                continue;
            };
            let Finished {
                sps,
                header,
                order_count,
                mut decoded,
            } = finished;
            if place == 0 {
                frames.reverse();
                decoded.views = std::mem::take(&mut frames);
            }
            let frame = view.dpb.finish_picture(&sps, &header, order_count, decoded);
            frames.extend(frame);
        }
    }

    /// Decodes the picture whose slices have all arrived.
    fn decode_picture(&mut self) {
        let other_views = self.other_views(self.current, None);
        let view = &mut self.views[self.current];
        let Some(mut picture) = view.picture.take() else {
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
        let mut references = view.dpb.nearest(&header, order_count);
        let other_views = other_views.references(header.parity());
        references.extend(other_views.filter(|other| {
            let of_other = &other.view.picture;
            (of_other.width, of_other.format) == (shared.width, shared.format)
        }));
        let can_conceal = !references.is_empty();
        // The first field starts a frame, and the second one completes it.
        let half = view.half.take().map(|(half, _)| half);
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
        view.half = next_half;
        let job = Job {
            picture,
            slices: std::mem::take(&mut view.slices),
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
            view_id: header.view.map_or(0, |view| view.view_id),
            views: Vec::new(),
        };
        self.views[self.current].finished = Some(Finished {
            sps,
            header,
            order_count,
            decoded,
        });
    }

    /// The pictures of the current moment that the one of the view at `place`
    /// can be predicted from. Without `views`, that is only to conceal losses.
    fn other_views(&self, place: usize, views: Option<(&Views, ViewHeader)>) -> OtherViews {
        let Some((picture, others)) = (self.views[place].picture.as_ref())
            .filter(|_| place > 0)
            .map(|picture| (picture, &self.views[..place]))
        else {
            return OtherViews::default();
        };
        let pictures = others.iter().map(|other| {
            let finished = other.finished.as_ref()?;
            let is_alike = finished.header.parity() == picture.first_header.parity()
                && finished.sps.format() == picture.format
                && finished.sps.pic_width_in_mbs == picture.sps.pic_width_in_mbs
                && finished.sps.frame_height_in_mbs() == picture.sps.frame_height_in_mbs();
            is_alike.then(|| {
                other
                    .dpb
                    .other_view(finished.order_count, &finished.decoded)
            })
        });
        let excluded = (0..place).filter(|&place| {
            let finished = others[place].finished.as_ref();
            let view = finished.and_then(|finished| finished.header.view);
            view.is_some_and(|view| !view.is_inter_view)
        });
        let lists = views.map(|(views, header)| views.references(place, header).clone());
        OtherViews {
            pictures: pictures.collect(),
            lists: lists.unwrap_or_default(),
            excluded: excluded.collect(),
        }
    }

    /// Completes a frame whose second field did not come.
    fn close_frame(&mut self, view: usize) {
        if let Some((half, sps)) = self.views[view].half.take() {
            let frame = half.frame.picture().clone();
            self.run(Task::Complete(half), frame);
            self.views[view].dpb.close_frame(&sps);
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
        let sps_id = usize::from(pps.seq_parameter_set_id);
        let mut views = None;
        let mut place = 0;
        let sps = match nal.view.filter(|_| nal.kind == NalType::ViewSlice) {
            None => self.sps[sps_id].clone(),
            Some(view) => {
                let subset = self.subset_sps[sps_id].as_ref();
                let subset = subset.ok_or(Error::MissingParameterSet)?;
                let all =
                    (subset.views.clone()).ok_or(Error::Unsupported("this kind of 3D video"))?;
                place = (all.place(view.view_id).filter(|&place| place > 0))
                    .ok_or(Error::Invalid("view_id"))?;
                if place >= MAX_VIEWS {
                    return Err(Error::Unsupported("more than 16 views"));
                }
                views = Some((all, view));
                Some(subset.sps.clone())
            }
        };
        let sps = sps.ok_or(Error::MissingParameterSet)?;
        check_supported(&sps)?;
        let (header, reader) = SliceHeader::parse(&nal, &sps, &pps)?;
        let start = reader.position();
        if let Some(picture) = &self.views[self.current].picture {
            let first = &picture.first_header;
            // The copy of an IDR picture does not have to be one. It is no use
            // then, because the references are not the same.
            let is_other_kind = header.idr != first.idr || !Arc::ptr_eq(&sps, &picture.sps);
            if header.redundant_pic_cnt > 0 && is_other_kind {
                return Ok(());
            }
            if place == self.current && !first.same_picture(&header) {
                self.finish_picture();
            }
        }
        if place != self.current || self.views[place].finished.is_some() {
            // Later views belong to the same moment, others to the next one.
            match place > self.current {
                true => self.decode_picture(),
                false => self.finish_picture(),
            }
            self.current = place;
        }
        while self.views.len() <= place {
            let dpb = Dpb::for_other_view(self.views.len());
            self.views.push(ViewDecoder {
                dpb,
                ..ViewDecoder::default()
            });
        }
        if matches!(header.slice_type, SliceType::Sp | SliceType::Si) {
            return Err(Error::Unsupported("SP and SI slices"));
        }
        if self.views[place].picture.is_none() {
            self.start_picture(place, &sps, &header);
        }
        let other_views = match &views {
            Some((views, header)) => self.other_views(place, Some((views, *header))),
            None => OtherViews::default(),
        };
        let view = &mut self.views[place];
        let picture = view.picture.as_mut().expect("it was started");
        // Without threads, all that comes before a copy is decoded already.
        if self.pool.is_none() && header.redundant_pic_cnt > 0 && !picture.needs_copy(&header) {
            return Ok(());
        }
        let groups = match &pps.slice_groups {
            Some(groups) => Some(GroupMap::new(&sps, groups, &header)?),
            None => None,
        };
        let order_count = picture.order_count;
        let references = view
            .dpb
            .reference_lists(&sps, &header, order_count, &other_views);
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
        view.slices.push(slice);
        Ok(())
    }

    /// Starts a picture with its first slice.
    fn start_picture(&mut self, place: usize, sps: &Arc<Sps>, header: &SliceHeader) {
        if !self.views[place].dpb.completes_frame(sps, header) {
            match place {
                // Nothing more will come for the frames of the other views.
                0 => (0..self.views.len()).for_each(|view| self.close_frame(view)),
                _ => self.close_frame(place),
            }
        }
        let first = self.views[0].finished.as_ref();
        // All that comes with the picture of the first view goes for all.
        let number = first.map(|first| first.decoded.number);
        let messages = match place {
            0 => std::mem::take(&mut self.messages),
            _ => Vec::new(),
        };
        if number.is_none() {
            self.recovery = messages.iter().rev().find_map(RecoveryPoint::read);
        }
        let in_chunks = self.pool.is_some();
        let view = &mut self.views[place];
        let started = view.dpb.start_picture(sps, header, self.recovery, number);
        let mut picture = Picture::new(sps.clone(), header.clone(), started, in_chunks);
        picture.timestamp = self.timestamp;
        picture.timing = sps.vui.as_ref().and_then(|vui| {
            let mut latest = messages.iter().rev();
            latest.find_map(|message| PictureTiming::read(message, vui))
        });
        picture.messages = messages;
        let order_count = picture.order_count;
        view.picture = Some(picture);
        // If they are not of the same moment, some were lost in between.
        let is_other_moment = |other: &ViewDecoder| {
            let finished = other.finished.as_ref();
            finished.is_some_and(|finished| finished.order_count != order_count)
        };
        if self.views.iter().any(is_other_moment) {
            let picture = self.views[place].picture.take();
            self.finish_picture();
            self.views[place].picture = picture;
        }
    }

    #[cfg(test)]
    pub(crate) fn dpb(&self) -> &Dpb {
        &self.views[0].dpb
    }
}

/// Whether the decoder has every feature the parameter set asks for.
fn check_supported(sps: &Sps) -> Result<()> {
    let missing = [(
        sps.separate_colour_plane_flag,
        "separately coded colour planes",
    )];
    match missing.iter().find(|(present, _)| *present) {
        Some((_, feature)) => Err(Error::Unsupported(feature)),
        None => Ok(()),
    }
}
