use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;

use crate::dpb::{Base, Decoded, Dpb, OrderCount, OtherViews, Quality};
use crate::error::{Error, Result};
use crate::frame::Frame;
use crate::job::{HalfFrame, Job, Slice, Task};
use crate::layers::{LayerSlice, Layers, Pending, pair_fields};
use crate::nal::{self, AvcConfig, NalType, NalUnit, ViewHeader};
use crate::partitions::{Part, Partitions};
use crate::picture::Picture;
use crate::pool::{Pool, Work};
use crate::pps::Pps;
use crate::sei::{self, PictureTiming, RecoveryPoint, SeiMessage};
use crate::shared::SharedPicture;
use crate::slice::{SliceHeader, SliceType};
use crate::slice_context::SliceContext;
use crate::slice_groups::GroupMap;
use crate::sps::{Sps, SpsExtension};
use crate::views::{MAX_VIEWS, SubsetSps, Views};

/// How many messages to keep for the next picture. If none can be decoded, they
/// must not pile up forever.
const MAX_MESSAGES: usize = 256;

/// How many places each view has in [`Decoder::views`], for the case that its colour
/// planes are coded separately. Otherwise only the first one is used.
const PLANES: usize = 3;

/// Decodes a sequence of NAL units into frames.
pub struct Decoder {
    pub(crate) sps: [Option<Arc<Sps>>; 32],
    /// Those for other views have numbers of their own.
    subset_sps: [Option<SubsetSps>; 32],
    /// Those of alpha planes.
    alpha_sps: [Option<Arc<Sps>>; 32],
    pps: Vec<Option<Arc<Pps>>>,
    /// In decoding order, [`PLANES`] places for each view. Those after the first one
    /// come with their first slice.
    views: Vec<ViewDecoder>,
    /// The first place of the view that the last slice was for.
    current: usize,
    decodes_all_views: bool,
    decodes_all_layers: bool,
    decodes_alpha: bool,
    /// In luma samples.
    max_picture_size: usize,
    /// Used from the first parameter set for higher layers on.
    layers: Option<Layers>,
    /// From the unit before a slice of the first view.
    prefix: Option<NalUnit>,
    /// The recovery point of the current pictures.
    recovery: Option<RecoveryPoint>,
    /// For the next picture.
    timestamp: Option<i64>,
    messages: Vec<SeiMessage>,
    /// Bytes of the length before each NAL unit of a sample.
    length_size: usize,
    pool: Option<Pool<Task>>,
    /// The latest pictures that went to the pool.
    in_progress: VecDeque<Arc<SharedPicture>>,
}

/// What there is of each view, or of each colour plane of it.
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

impl fmt::Debug for Decoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Decoder")
            .field("threads", &self.pool.as_ref().map_or(0, Pool::size))
            .field("decodes_all_views", &self.decodes_all_views)
            .field("decodes_all_layers", &self.decodes_all_layers)
            .field("decodes_alpha", &self.decodes_alpha)
            .field("max_picture_size", &self.max_picture_size)
            .finish_non_exhaustive()
    }
}

impl Decoder {
    /// A decoder that waits for its first parameter sets.
    pub fn new() -> Decoder {
        Decoder {
            sps: [const { None }; 32],
            subset_sps: [const { None }; 32],
            alpha_sps: [const { None }; 32],
            pps: vec![None; 256],
            views: vec![ViewDecoder::default()],
            current: 0,
            decodes_all_views: false,
            decodes_all_layers: false,
            decodes_alpha: false,
            max_picture_size: usize::MAX,
            layers: None,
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
        self.remove_other_views();
        self.decodes_all_views = all;
    }

    /// Whether to decode the alpha plane that some video has, for
    /// [`Frame::alpha`]. That is off at the start, because it is as much work as another
    /// picture without colours. It has no effect together with
    /// [`Decoder::decode_all_views`] or on video with several layers.
    ///
    /// Frames come a little later with this, when the next one starts.
    pub fn decode_alpha(&mut self, alpha: bool) {
        self.remove_other_views();
        self.decodes_alpha = alpha;
    }

    /// Refuses pictures with more than `samples` luma samples, which is width times
    /// height, with [`Error::PictureTooLarge`]. At the start all sizes are allowed
    /// that the standard knows, up to 35.7 million.
    ///
    /// This is for files that nobody can vouch for. A few bytes are enough to ask for
    /// the largest pictures, and up to 17 of them can be in memory at once, or as many
    /// for each view with [`Decoder::decode_all_views`].
    ///
    /// What counts is the size before cropping, which is in steps of 16, or of 32 for
    /// the height of interlaced video. So 1920 * 1088 is needed for 1080p.
    pub fn set_max_picture_size(&mut self, samples: usize) {
        self.max_picture_size = samples;
    }

    fn check_size(&self, sps: &Sps) -> Result<()> {
        let macroblocks = sps.pic_width_in_mbs as usize * sps.frame_height_in_mbs() as usize;
        match macroblocks * 256 > self.max_picture_size {
            true => Err(Error::PictureTooLarge),
            false => Ok(()),
        }
    }

    fn remove_other_views(&mut self) {
        self.finish_picture();
        for view in 1..self.views.len() {
            self.close_frame(view);
        }
        self.views.truncate(1);
        self.current = 0;
    }

    /// Whether to decode all layers of scalable video (SVC), for the largest
    /// picture in the best quality. That is off at the start, so that only the
    /// basic layer is decoded, which takes much less time.
    ///
    /// Frames come a little later with this, when the next one starts. Because
    /// the layers are decoded together then, [`Decoder::decode_nal`] does not
    /// report errors in the macroblocks of a slice. [`Frame::is_damaged`] tells
    /// about them.
    ///
    /// Streams can be thinned out by leaving out whole layers of single pictures.
    /// So a frame does not count as damaged if all that is missing is the layer
    /// with its best quality.
    pub fn decode_all_layers(&mut self, all: bool) {
        self.flush_pictures();
        self.layers = None;
        self.subset_sps = [const { None }; 32];
        self.decodes_all_layers = all;
    }

    /// Decodes one NAL unit, given without its start code.
    ///
    /// An error concerns this NAL unit only: the decoder can go on with the
    /// next one. Macroblocks lost that way are concealed and counted in the
    /// frame.
    ///
    /// Slices in data partitions are decoded later, when all parts are there. What
    /// is wrong or missing in them only shows in [`Frame::is_damaged`].
    pub fn decode_nal(&mut self, data: &[u8]) -> Result<()> {
        let mut nal = NalUnit::parse(data)?;
        let prefix = self.prefix.take();
        match nal.kind {
            NalType::Slice | NalType::IdrSlice => {
                if self.layers.is_some() {
                    return self.layer_slice(nal, prefix);
                }
                nal.view = prefix.and_then(|prefix| prefix.view);
                self.slice(nal)
            }
            NalType::ViewSlice if self.decodes_all_views && self.layers.is_none() => {
                self.slice(nal)
            }
            NalType::LayerSlice if self.layers.is_some() => self.layer_slice(nal, None),
            NalType::Prefix if self.decodes_all_views || self.decodes_all_layers => {
                self.prefix = Some(nal);
                Ok(())
            }
            NalType::SubsetSps if self.decodes_all_views || self.decodes_all_layers => {
                self.finish_before_parameters();
                let sps = SubsetSps::parse(&nal.rbsp)?;
                // A stream has more layers or more views, but not both.
                let has_layers = self.decodes_all_layers && sps.layers.is_some();
                if has_layers != self.layers.is_some() {
                    self.flush_pictures();
                    self.layers = has_layers.then(Layers::default);
                }
                let id = usize::from(sps.sps.seq_parameter_set_id);
                let result = self.check_size(&sps.sps);
                self.subset_sps[id] = Some(sps);
                result
            }
            NalType::PartitionA if self.layers.is_none() => self.slice(nal),
            NalType::PartitionB => self.partition(0, nal.rbsp),
            NalType::PartitionC => self.partition(1, nal.rbsp),
            NalType::Sps => {
                self.finish_before_parameters();
                let sps = Sps::parse(&nal.rbsp)?;
                let id = usize::from(sps.seq_parameter_set_id);
                // It is kept in any case: slices must not use the one before it.
                let result = self.check_size(&sps);
                self.sps[id] = Some(Arc::new(sps));
                self.alpha_sps[id] = None;
                result
            }
            NalType::SpsExtension => {
                self.finish_before_parameters();
                let extension = SpsExtension::parse(&nal.rbsp)?;
                let id = usize::from(extension.seq_parameter_set_id);
                let sps = self.sps[id].as_ref().ok_or(Error::MissingParameterSet)?;
                self.alpha_sps[id] = sps.of_alpha(&extension).map(Arc::new);
                Ok(())
            }
            NalType::AlphaSlice
                if self.decodes_alpha && !self.decodes_all_views && self.layers.is_none() =>
            {
                self.slice(nal)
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
            | NalType::LayerSlice
            | NalType::PartitionA
            | NalType::AlphaSlice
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
        self.layers = self.layers.take().map(|_| Layers::default());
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
        self.flush_pictures();
        self.views[0].dpb.output_all();
        for picture in self.in_progress.drain(..) {
            picture.outcome();
        }
    }

    fn flush_pictures(&mut self) {
        self.finish_picture();
        for view in 0..self.views.len() {
            self.close_frame(view);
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
        self.start_layers();
        self.decode_picture();
        for planes in self.views.chunks_mut(PLANES) {
            let finished = planes.iter_mut().filter_map(|view| view.finished.as_mut());
            let mut shown: Vec<_> = finished.map(|plane| &mut plane.decoded.show).collect();
            // The planes of a frame only make sense together.
            let is_any = shown.iter().any(|show| **show);
            shown.iter_mut().for_each(|show| **show = is_any);
        }
        let mut planes = Vec::new();
        let mut frames = Vec::new();
        // The first plane takes the frames of the others, and so does the first view.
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
            if place % PLANES == 0 {
                decoded.planes = std::mem::take(&mut planes);
            }
            if place == 0 {
                frames.reverse();
                decoded.views = std::mem::take(&mut frames);
            }
            let frame = view.dpb.finish_picture(&sps, &header, order_count, decoded);
            match place % PLANES {
                0 => frames.extend(frame),
                _ => planes.extend(frame),
            }
        }
    }

    /// Decodes the picture whose slices have all arrived. There are three if the planes
    /// are coded separately.
    fn decode_picture(&mut self) {
        let open = self.views[self.current..].iter().take(PLANES);
        let mut open = open.filter_map(|view| view.picture.as_ref());
        let first = open.next().filter(|first| first.format.is_single_plane);
        if let Some((sps, header)) = first.map(|first| (first.sps.clone(), &first.first_header)) {
            let header = header.clone();
            for plane in 0..PLANES {
                // One without any slices is concealed.
                let place = self.current + plane;
                self.add_view(place);
                if self.views[place].picture.is_none() {
                    let colour_plane_id = plane as u8;
                    let header = SliceHeader {
                        colour_plane_id,
                        ..header.clone()
                    };
                    self.start_picture(place, &sps, &header);
                }
            }
        }
        for place in 0..self.views.len() {
            self.decode_view(place);
        }
    }

    fn decode_view(&mut self, place: usize) {
        let other_views = self.other_views(place, None);
        let view = &mut self.views[place];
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
        let (layers, base) = match self.layers.as_mut().filter(|layers| !layers.is_empty()) {
            Some(layers) => {
                let (layers, base) = layers.prepare(&mut picture, &view.dpb);
                (Some(layers), base)
            }
            None => (None, Base::default()),
        };
        let mut references = view.dpb.nearest(&header, order_count);
        let other_views = other_views.references(header.parity());
        references.extend(other_views.filter(|other| {
            let of_other = &other.view.picture;
            (of_other.width, of_other.format) == (shared.width, shared.format)
        }));
        let can_conceal = !references.is_empty();
        // The first field starts a frame, and the second one completes it.
        let (frame, half) = pair_fields(&mut view.half, &shared, &header, &sps, number);
        let latest = match (&frame, &half) {
            (Some(frame), Some(_)) => frame.clone(),
            _ => shared.clone(),
        };
        let job = Job {
            picture,
            slices: std::mem::take(&mut view.slices),
            references,
            frame: half,
            layers,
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
            view_id: match place % PLANES {
                0 => header.view.map_or(0, |view| view.view_id),
                plane => plane as u16,
            },
            views: Vec::new(),
            planes: Vec::new(),
            base,
        };
        self.views[place].finished = Some(Finished {
            sps,
            header,
            order_count,
            decoded,
        });
    }

    /// Starts the picture that the layers of the current moment make up.
    fn start_layers(&mut self) {
        let Some(mut layers) = self.layers.take() else {
            return;
        };
        match layers.choose() {
            Some((sps, header)) => {
                self.layers = Some(layers);
                self.start_picture(0, &sps, &header);
            }
            None => {
                layers.clear();
                self.layers = Some(layers);
            }
        }
    }

    /// Adds a slice to those of the current moment. `prefix` is the unit before a
    /// slice of the lowest layer.
    fn layer_slice(&mut self, nal: NalUnit, prefix: Option<NalUnit>) -> Result<()> {
        let pps_id = SliceHeader::peek_pps_id(&nal.rbsp)?;
        let pps = self.pps[usize::from(pps_id)].clone();
        let pps = pps.ok_or(Error::MissingParameterSet)?;
        let sps_id = usize::from(pps.seq_parameter_set_id);
        let subset = self.subset_sps[sps_id].as_ref();
        let (sps, layer_sps) = match nal.kind {
            NalType::LayerSlice => {
                let subset = subset.ok_or(Error::MissingParameterSet)?;
                let layers = subset.layers.as_ref();
                let layers = layers.ok_or(Error::Unsupported("this kind of scalable video"))?;
                (subset.sps.clone(), Some(layers))
            }
            _ => {
                let sps = self.sps[sps_id].clone();
                (sps.ok_or(Error::MissingParameterSet)?, None)
            }
        };
        self.check_size(&sps)?;
        if sps.separate_colour_plane_flag {
            // The standard does not allow this.
            return Err(Error::Invalid("separate_colour_plane_flag"));
        }
        if !Layers::supports(&sps) {
            return Err(Error::Unsupported("this format in scalable video"));
        }
        let (header, layer, reader) = SliceHeader::parse_layer(&nal, &sps, &pps, layer_sps)?;
        if matches!(header.slice_type, SliceType::Sp | SliceType::Si) {
            return Err(Error::Invalid("slice_type"));
        }
        let start = reader.position();
        let layer = match layer {
            Some(layer) => layer,
            None => LayerSlice::of_lowest(&nal, prefix.as_ref())?,
        };
        let slice = Pending {
            header,
            layer,
            sps,
            pps,
            rbsp: nal.rbsp,
            start,
        };
        if self
            .layers
            .as_ref()
            .is_some_and(|layers| layers.starts_with(&slice))
        {
            self.finish_picture();
        }
        if let Some(layers) = &mut self.layers {
            layers.add(slice);
        }
        Ok(())
    }

    /// The pictures of the current moment that the one of the view at `place`
    /// can be predicted from. Without `views`, that is only to conceal losses.
    fn other_views(&self, place: usize, views: Option<(&Views, ViewHeader)>) -> OtherViews {
        let Some((picture, others)) = (self.views[place].picture.as_ref())
            .filter(|picture| picture.sps.alpha.is_none())
            .map(|picture| (picture, &self.views[..place]))
        else {
            return OtherViews::default();
        };
        // A colour plane is only predicted from the same one of other views.
        let others = others.iter().skip(place % PLANES).step_by(PLANES);
        let pictures = others.clone().map(|other| {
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
        let excluded = others.enumerate().filter_map(|(place, other)| {
            let view = other.finished.as_ref()?.header.view?;
            (!view.is_inter_view).then_some(place)
        });
        let lists = views.map(|(views, header)| views.references(place / PLANES, header).clone());
        OtherViews {
            pictures: pictures.collect(),
            lists: lists.unwrap_or_default(),
            excluded: excluded.collect(),
        }
    }

    /// Completes a frame whose second field did not come.
    fn close_frame(&mut self, view: usize) {
        if let Some(layers) = self.layers.as_mut().filter(|_| view == 0) {
            for half in layers.close_frames() {
                half.complete(None);
            }
        }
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

    fn slice(&mut self, mut nal: NalUnit) -> Result<()> {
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
                place *= PLANES;
                views = Some((all, view));
                Some(subset.sps.clone())
            }
        };
        let mut sps = sps.ok_or(Error::MissingParameterSet)?;
        self.check_size(&sps)?;
        if nal.kind == NalType::AlphaSlice {
            let view = &self.views[0];
            let open = (view.picture.as_ref()).map(|open| (&open.sps, &open.first_header));
            let first = open.or((view.finished.as_ref()).map(|done| (&done.sps, &done.header)));
            let first = first.filter(|(first_sps, _)| Arc::ptr_eq(first_sps, &sps));
            let alpha_sps = self.alpha_sps[sps_id].clone();
            let (Some((_, first)), Some(alpha_sps)) = (first, alpha_sps) else {
                // It is something else, or its picture is lost.
                return Ok(());
            };
            if sps.separate_colour_plane_flag {
                return Err(Error::Unsupported(
                    "alpha with separately coded colour planes",
                ));
            }
            // The rest is as for the picture it belongs to.
            nal.kind = match first.idr {
                true => NalType::IdrSlice,
                false => NalType::Slice,
            };
            sps = alpha_sps;
            place = PLANES;
        }
        let (header, reader) = SliceHeader::parse(&nal, &sps, &pps)?;
        let mut reader = reader;
        let partitions = match nal.kind {
            NalType::PartitionA => Some(Partitions {
                id: reader.ue()?,
                ..Partitions::default()
            }),
            _ => None,
        };
        let start = reader.position();
        let mut open = self.views.iter().filter_map(|view| view.picture.as_ref());
        if let Some(picture) = open.next() {
            let first = &picture.first_header;
            // The copy of an IDR picture does not have to be one. It is no use
            // then, because the references are not the same.
            let is_other_kind = header.idr != first.idr || !Arc::ptr_eq(&sps, &picture.sps);
            if header.redundant_pic_cnt > 0 && is_other_kind {
                return Ok(());
            }
            // Planes that are coded separately must have the same parameters.
            let is_other_format =
                sps.separate_colour_plane_flag && !Arc::ptr_eq(&sps, &picture.sps);
            if place == self.current && (is_other_format || !first.same_picture(&header)) {
                self.finish_picture();
            }
        }
        self.add_view(place);
        if place != self.current || self.views[place].finished.is_some() {
            // Later views belong to the same moment, others to the next one.
            match place > self.current {
                true => self.decode_picture(),
                false => self.finish_picture(),
            }
            // If the slices before are of another kind, there can be one already.
            if self.views[place..]
                .iter()
                .any(|view| view.finished.is_some())
            {
                self.finish_picture();
            }
            self.current = place;
        }
        // The slices of planes that are coded separately can come in turns.
        if sps.separate_colour_plane_flag {
            place += usize::from(header.colour_plane_id);
            self.add_view(place);
        }
        // The Extended profile does not have these together with anything from others.
        if pps.entropy_coding_mode_flag
            || pps.transform_8x8_mode_flag
            || (
                sps.chroma_array_type(),
                sps.bit_depth_luma,
                sps.bit_depth_chroma,
            ) != (1, 8, 8)
            || sps.qpprime_y_zero_transform_bypass_flag
        {
            if matches!(header.slice_type, SliceType::Sp | SliceType::Si) {
                return Err(Error::Unsupported("SP and SI slices of this kind"));
            }
            if partitions.is_some() {
                return Err(Error::Unsupported("data partitioning of this kind"));
            }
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
        // Data partitions have to wait for each other, and other slices for them.
        let can_wait = self.pool.is_some() || partitions.is_some() || !view.slices.is_empty();
        // Otherwise all that comes before a copy is decoded already.
        if !can_wait && header.redundant_pic_cnt > 0 && !picture.needs_copy(&header) {
            return Ok(());
        }
        let groups = match &pps.slice_groups {
            Some(groups) => Some(GroupMap::new(&sps, groups, &header)?),
            None => None,
        };
        let order_count = picture.order_count;
        let references =
            view.dpb
                .reference_lists(&sps, &header, order_count, &other_views, Quality::Full);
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
            partitions,
        };
        if !can_wait {
            return slice.decode(picture);
        }
        view.slices.push(slice);
        Ok(())
    }

    /// Prepares for the view or plane at `place`.
    fn add_view(&mut self, place: usize) {
        while self.views.len() <= place {
            let dpb = Dpb::for_other_view(self.views.len());
            self.views.push(ViewDecoder {
                dpb,
                ..ViewDecoder::default()
            });
        }
    }

    /// Adds data partition B (0) or C (1) to its slice.
    fn partition(&mut self, which: usize, rbsp: Vec<u8>) -> Result<()> {
        const LOST_SLICE: Error = Error::Invalid("slice_id");
        let id = Part::peek_id(&rbsp)?;
        let slices = self.views[self.current].slices.iter_mut().rev();
        let mut slices = slices.filter(|slice| {
            let partitions = slice.partitions.as_ref();
            partitions.is_some_and(|partitions| partitions.id == id)
        });
        // The slice may have copies with the same number.
        let first = slices.next().ok_or(LOST_SLICE)?;
        let (part, redundant_pic_cnt) = Part::parse(rbsp, &first.pps)?;
        let slice = std::iter::once(first)
            .chain(slices)
            .find(|slice| slice.header.redundant_pic_cnt == redundant_pic_cnt);
        let partitions = slice.and_then(|slice| slice.partitions.as_mut());
        let place = &mut partitions.ok_or(LOST_SLICE)?.parts[which];
        if place.is_some() {
            return Err(LOST_SLICE);
        }
        *place = Some(part);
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
        // All that comes with the first picture of a moment goes for all.
        let number = self.views.iter().find_map(|view| {
            let finished = view.finished.as_ref();
            let open = view.picture.as_ref();
            (finished.map(|finished| finished.decoded.number))
                .or(open.map(|open| open.trust.number))
        });
        if number.is_none() {
            self.recovery = self.messages.iter().rev().find_map(RecoveryPoint::read);
        }
        let messages = match place {
            0 => std::mem::take(&mut self.messages),
            _ => Vec::new(),
        };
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
        // The other planes of a view follow the first one, whatever is wrong with them.
        let planes = self.views[place - place % PLANES..].iter().take(PLANES);
        if planes.filter(|plane| plane.picture.is_some()).count() > 1 {
            return;
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Decodes whatever can be decoded. Returns the frames and the error count.
    fn decode<'a>(
        units: impl IntoIterator<Item = &'a [u8]>,
        threads: usize,
    ) -> (Vec<Frame>, usize) {
        let mut decoder = Decoder::with_threads(threads);
        let results = units.into_iter().map(|unit| decoder.decode_nal(unit));
        let errors = results.filter(Result::is_err).count();
        decoder.flush();
        let frames = std::iter::from_fn(|| decoder.next_frame()).collect();
        (frames, errors)
    }

    #[test]
    fn redundant_slices_replace_lost_ones() {
        let stream = include_bytes!("../tests/data/random-groups.h264");
        let intact = decode(nal::annex_b_units(stream), 0).0;
        // For each slice whether it is a redundant one, its picture and its first
        // macroblock. Each picture has its own picture parameter set.
        let (mut sps, mut pps, mut picture) = (None, None, 0);
        let mut slices = Vec::new();
        for unit in nal::annex_b_units(stream) {
            let nal = NalUnit::parse(unit).unwrap();
            slices.push(match nal.kind {
                NalType::Sps => {
                    sps = Some(Sps::parse(&nal.rbsp).unwrap());
                    None
                }
                NalType::Pps => {
                    pps = Some(Pps::parse(&nal.rbsp, |_| 1).unwrap());
                    picture += 1;
                    None
                }
                _ => {
                    let (sps, pps) = (sps.as_ref().unwrap(), pps.as_ref().unwrap());
                    let (header, _) = SliceHeader::parse(&nal, sps, pps).unwrap();
                    let is_copy = header.redundant_pic_cnt > 0;
                    Some((is_copy, picture, header.first_mb_in_slice))
                }
            });
        }
        let has_copy = |slice: &Option<(bool, u32, u32)>| {
            slice.is_some_and(|(is_copy, picture, first)| {
                !is_copy && slices.contains(&Some((true, picture, first)))
            })
        };
        let units = || nal::annex_b_units(stream).zip(&slices);
        assert!(slices.iter().filter(|slice| has_copy(slice)).count() > 40);

        // Every slice with a copy is lost.
        let kept = || {
            units()
                .filter(|(_, slice)| !has_copy(slice))
                .map(|(u, _)| u)
        };
        let (frames, errors) = decode(kept(), 0);
        assert_eq!(errors, 0);
        assert!(frames == intact);
        assert!(decode(kept(), 2).0 == intact);

        // They end early.
        let cut = || {
            units().map(|(unit, slice)| match has_copy(slice) {
                true => &unit[..unit.len() * 2 / 3],
                false => unit,
            })
        };
        let (frames, errors) = decode(cut(), 0);
        assert!(errors > 0);
        assert!(frames == intact);
        assert!(decode(cut(), 2).0 == intact);
    }

    #[test]
    fn a_missing_field_is_filled_in() {
        let stream = include_bytes!("../tests/data/random-fields.h264");
        // The stream ends before the second field of its last such frame. Each
        // picture has its own picture parameter set.
        let mut units: Vec<_> = nal::annex_b_units(stream).collect();
        let sps = Sps::parse(&NalUnit::parse(units[0]).unwrap().rbsp).unwrap();
        let is_field = |pair: &[&[u8]]| {
            let [pps, slice] = [0, 1].map(|i| NalUnit::parse(pair[i]).unwrap());
            pps.kind == NalType::Pps && {
                let pps = Pps::parse(&pps.rbsp, |_| 1).unwrap();
                let (header, _) = SliceHeader::parse(&slice, &sps, &pps).unwrap();
                header.field_pic_flag
            }
        };
        let last = units.windows(2).rposition(is_field).unwrap();
        units.truncate(last);
        for threads in [0, 2] {
            let damaged = decode(units.iter().copied(), threads).0;
            let is_incomplete = |frame: &&Frame| frame.missing_macroblocks() > 0;
            let incomplete: Vec<_> = damaged.iter().filter(is_incomplete).collect();
            let [half] = incomplete[..] else {
                panic!("{} frames are incomplete", incomplete.len());
            };
            assert_eq!(half.missing_macroblocks(), 6 * 6 / 2);
            let rows: Vec<_> = half.rows(0).unwrap().collect();
            assert!(rows.chunks(2).all(|pair| pair[0] == pair[1]));
        }
    }
}
