//! An H.264 encoder. **Unfinished**: only there with the Cargo feature
//! `unstable-encoder`, and anything here can change in any release.
//!
//! It makes streams of the High profile or a simpler one from progressive 8-bit 4:2:0
//! video: key frames, P-frames and B-frames, each a single slice. [`RateControl`] sets
//! their quality or the bit rate. Every key frame is an IDR picture, so that decoding can
//! start there.
//!
//! The stream can be stored as it is, see [`StreamFormat::StartCodes`]. This module does
//! not write other files, but has what programs for MP4 and MKV need:
//! [`StreamFormat::Lengths`], [`Encoder::config`] and the times in [`Packet`].
//!
//! ```no_run
//! use r264_tracer::encoder::{Encoder, Image, Settings};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let (width, height) = (640, 360);
//! let mut settings = Settings::new(width, height);
//! settings.frame_rate = Some((30, 1));
//! let mut encoder = Encoder::new(settings)?;
//! let mut stream = Vec::new();
//! for number in 0..30 {
//!     let grey = vec![128; width * height * 3 / 2];
//!     encoder.encode(&Image::from_i420(&grey, width, height)?, number)?;
//!     while let Some(packet) = encoder.next_packet() {
//!         stream.extend(packet.data);
//!     }
//! }
//! encoder.flush();
//! while let Some(packet) = encoder.next_packet() {
//!     stream.extend(packet.data);
//! }
//! std::fs::write("grey.h264", stream)?;
//! # Ok(())
//! # }
//! ```

mod approximate;
mod bits;
mod cabac;
mod cavlc;
mod clean;
mod cost;
mod count;
mod detail;
mod effort;
mod finish;
mod headers;
mod in_order;
mod interpolated;
mod job;
mod keep;
mod lookahead;
mod passes;
mod planner;
mod quantize;
mod rate;
mod row;
mod search;
mod syntax;
#[cfg(test)]
mod tests;
mod transform;
mod trellis;
mod weights;
mod write;

use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;

use crate::dpb::{Dpb, OrderCount, Reference};
use crate::macroblock::slice_contexts;
use crate::nal::NalUnit;
use crate::picture::Picture;
use crate::pool::Pool;
use crate::pps::Pps;
use crate::recovery::Damage;
use crate::scaling::LevelScale;
use crate::shared::{SharedPicture, View};
use crate::slice::SliceHeader;
use crate::slice_context::SliceContext;
use crate::sps::{ColourDescription, Sps};
use approximate::exp2;
use bits::write_nal;
use cabac::CabacEncoder;
use cavlc::CavlcEncoder;
use clean::clean;
use effort::{EFFORTS, Effort};
use finish::{Finisher, Margins};
use headers::{Headers, PPS_HEADER, SPS_HEADER, SliceKind, SliceStart};
use lookahead::{Hints, Lookahead, Role};
use passes::Measured;
pub use passes::{Analysis, FirstPass};
use planner::{Arrived, Background, Planned, Planner};
use quantize::{Quantizer, all_quantizers};
use rate::Rate;
use row::{Input, Origin};
use syntax::Entropy;
use weights::{Brightness, choose_weights};
use write::SliceWriter;

/// How much finer the quantizer of key frames is. All frames after them gain from
/// their quality.
const KEY_FRAME_BONUS: f32 = 4.0;

/// How much coarser that of B-frames is. Few frames or none are predicted from them.
const B_FRAME_MALUS: f32 = 3.0;

/// The same for those that others are predicted from.
const B_REFERENCE_MALUS: f32 = 1.5;

/// How much coarser the quantizer of a picture is.
fn role_offset(role: Role) -> f32 {
    match role {
        Role::Key => -KEY_FRAME_BONUS,
        Role::P => 0.0,
        Role::BReference => B_REFERENCE_MALUS,
        Role::B => B_FRAME_MALUS,
    }
}

/// More would take much memory for images that wait, and hardly change anything.
const LONGEST_LOOKAHEAD: u16 = 250;

/// Not even large pictures have work for more at the same time.
const MOST_THREADS: usize = 64;

/// Why something could not be encoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum EncodeError {
    /// Width and height have to be even and not zero.
    OddSize,
    /// No level of the standard allows pictures of this size at this frame rate.
    TooLarge,
    /// A setting is out of range. The text names it.
    InvalidSetting(&'static str),
    /// A plane of an image has fewer samples than it needs.
    ImageTooSmall,
    /// The text is not that of an [`Analysis`], or a part is missing.
    InvalidAnalysis,
    /// The [`Analysis`] is for a shorter video, or for one with another size or other
    /// settings for the kinds of frames.
    OtherVideo,
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EncodeError::OddSize => f.write_str("width and height have to be even and not zero"),
            EncodeError::TooLarge => f.write_str("size or frame rate is too large"),
            EncodeError::InvalidSetting(what) => write!(f, "invalid setting: {what}"),
            EncodeError::ImageTooSmall => f.write_str("a plane of the image is too small"),
            EncodeError::InvalidAnalysis => f.write_str("the result of the first pass is damaged"),
            EncodeError::OtherVideo => {
                f.write_str("the first pass had another video or other settings")
            }
        }
    }
}

impl std::error::Error for EncodeError {}

/// What decides about quality and size.
///
/// In all cases key frames get a better quality than others, and B-frames a worse one.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum RateControl {
    /// All macroblocks of a frame get the same quantizer, from 0 for the best quality to
    /// 51 for the smallest files. Each step of 6 makes differences twice as coarse.
    Quantizer(u8),
    /// About the same quality everywhere, from 0 for the best to 51 for the smallest files.
    /// The numbers mean about the same as in other encoders: 18 is for high quality, 23 is
    /// usual, and 28 makes files about half as large as that. The quantizer changes with how
    /// well errors can be seen and with how many of the next frames a macroblock is used for.
    Quality(f32),
    /// Bits in a second on average. The quality only changes slowly, so complex parts
    /// get more bits than others. This needs [`Settings::frame_rate`]. With a
    /// [`FirstPass`] the quality is about the same everywhere.
    Bitrate(u32),
}

/// A limit for players that have a certain bandwidth and memory.
///
/// The encoder keeps to it if that is possible with the coarsest quantizer. Frames that
/// turn out too large are encoded again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaxBitrate {
    /// How fast data arrives.
    pub bits_per_second: u32,
    /// How many bits can wait for decoding. The larger it is, the more a complex part
    /// can have for a while.
    pub buffer: u32,
}

/// Which tools of the standard the encoder can use. Players have to know them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Profile {
    /// For the simplest players (Constrained Baseline). There are no B-frames, no CABAC
    /// and no weights for fades, whatever the other settings say. Files get much
    /// larger.
    Baseline,
    /// Everything but the 8x8 transform. Only old players need this.
    Main,
    /// What nearly all players can show.
    High,
}

/// How [`Packet::data`] is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum StreamFormat {
    /// Each NAL unit has a start code, and parameter sets come before each key frame
    /// (Annex B). The data of all packets in a row is a complete `.h264` file.
    StartCodes,
    /// Each NAL unit comes after its length in four bytes. Parameter sets are only in
    /// [`Encoder::config`]. MP4 (as `avc1`) and MKV need this.
    Lengths,
}

/// What to encode and how.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Settings {
    /// In luma samples. It has to be even.
    pub width: usize,
    /// In luma samples. It has to be even.
    pub height: usize,
    /// Frames in a number of seconds, such as (30000, 1001) for 29.97 per second.
    /// The stream then says so, and decoders can tell whether they are fast enough.
    pub frame_rate: Option<(u32, u32)>,
    /// Width and height of a sample if they are not the same, such as (64, 45) for a
    /// widescreen DVD with 720x576. `None` says nothing about it.
    pub sample_aspect_ratio: Option<(u16, u16)>,
    /// Which colours the samples stand for. Without it, players guess from the size.
    pub colour_description: Option<ColourDescription>,
    /// Whether samples use all values from 0 to 255. Usually black is 16 and white is 235.
    pub is_full_range: bool,
    /// For a file of its own, or for MP4 and MKV.
    pub stream_format: StreamFormat,
    /// What players have to know.
    pub profile: Profile,
    /// Whether to use arithmetic coding (CABAC). Without it (CAVLC), files are larger, but
    /// simple players have less work.
    pub cabac: bool,
    /// Quality or bit rate.
    pub rate_control: RateControl,
    /// Needs [`Settings::frame_rate`], and goes with any [`RateControl`].
    pub max_bitrate: Option<MaxBitrate>,
    /// How many frames to look ahead, up to 250. That shows which parts are worth more
    /// bits, where B-frames help, and where a new scene starts, which then gets a key
    /// frame. Packets come that much later. 0 turns all of it off.
    pub lookahead: u16,
    /// Whether smooth areas get more bits and noisy ones fewer, because errors are
    /// harder to see there. [`RateControl::Quantizer`] does without.
    pub masking: bool,
    /// Whether errors in fine detail count less than others, because they are harder to see. In
    /// the High profile, the stream has scaling matrices for that, which make its steps up to
    /// four times as large. [`RateControl::Quantizer`] does without.
    pub frequency_weighting: bool,
    /// Whether to take noise out of frames that others are predicted from. Each of those has
    /// other noise, so this makes files smaller that are noisy. What does not look like noise
    /// stays, but film grain gets weaker. It needs a [`Settings::lookahead`] to know where
    /// things move, and [`RateControl::Quantizer`] does without.
    pub denoise: bool,
    /// After how many frames at most the next key frame comes, which is where players
    /// can start. 1 makes every frame one.
    pub key_frame_interval: u32,
    /// From how many of the last frames each one can be predicted, 1 to 16. More
    /// take longer, and make files a bit smaller. Large pictures can have fewer than
    /// asked for, because decoders do not have room for more.
    pub reference_frames: u8,
    /// How many B-frames there are at most between two other frames, 0 to 16. They can be
    /// predicted from both sides, which makes files smaller, but the encoder has to
    /// wait for the frame after them. With a [`Settings::lookahead`], there are fewer where
    /// that is better. Very large pictures have none, because decoders do not have room for
    /// two references.
    pub b_frames: u8,
    /// How fast to encode, from 0 for the smallest files to [`Settings::MAX_SPEED`]. The
    /// usual 2 takes less than half as long as 0, and makes files 5% larger at the same
    /// quality. The fastest takes about a third of that, and files are another 19% larger.
    pub speed: u8,
    /// How many threads to use at most, by default one for each core of the processor. With
    /// 1, only the one that calls does all the work. The stream does not depend on this, but
    /// with more than one and a lookahead, packets come a few images later.
    pub threads: usize,
}

impl Settings {
    /// The fastest [`Settings::speed`].
    pub const MAX_SPEED: u8 = EFFORTS.len() as u8 - 1;

    /// The usual settings for a size in luma samples.
    pub fn new(width: usize, height: usize) -> Settings {
        Settings {
            width,
            height,
            frame_rate: None,
            sample_aspect_ratio: None,
            colour_description: None,
            is_full_range: false,
            stream_format: StreamFormat::StartCodes,
            profile: Profile::High,
            cabac: true,
            rate_control: RateControl::Quality(23.0),
            max_bitrate: None,
            lookahead: 40,
            masking: true,
            frequency_weighting: true,
            denoise: true,
            key_frame_interval: 250,
            reference_frames: 3,
            b_frames: 7,
            speed: 2,
            threads: std::thread::available_parallelism().map_or(1, usize::from),
        }
    }

    fn check(&self) -> Result<(), EncodeError> {
        let is_odd = |size: usize| size == 0 || size % 2 != 0;
        if is_odd(self.width) || is_odd(self.height) {
            return Err(EncodeError::OddSize);
        }
        if let Some((frames, seconds)) = self.frame_rate {
            // The stream has twice the number of frames.
            if frames == 0 || seconds == 0 || frames > u32::MAX / 2 {
                return Err(EncodeError::InvalidSetting("frame_rate"));
            }
        }
        if matches!(self.sample_aspect_ratio, Some((0, _) | (_, 0))) {
            return Err(EncodeError::InvalidSetting("sample_aspect_ratio"));
        }
        // 0 stands for RGB, which needs 4:4:4.
        let colours = self.colour_description;
        if colours.is_some_and(|colours| colours.matrix_coefficients == 0) {
            return Err(EncodeError::InvalidSetting("colour_description"));
        }
        let (is_valid, needs_frame_rate) = match self.rate_control {
            RateControl::Quantizer(quantizer) => (quantizer <= 51, false),
            RateControl::Quality(quality) => ((0.0..=51.0).contains(&quality), false),
            RateControl::Bitrate(bits) => (bits > 0, true),
        };
        if !is_valid {
            return Err(EncodeError::InvalidSetting("rate_control"));
        }
        let max = self.max_bitrate;
        if max.is_some_and(|max| max.bits_per_second == 0 || max.buffer == 0) {
            return Err(EncodeError::InvalidSetting("max_bitrate"));
        }
        if self.frame_rate.is_none() && (needs_frame_rate || max.is_some()) {
            return Err(EncodeError::InvalidSetting("frame_rate"));
        }
        if self.lookahead > LONGEST_LOOKAHEAD {
            return Err(EncodeError::InvalidSetting("lookahead"));
        }
        if self.key_frame_interval == 0 {
            return Err(EncodeError::InvalidSetting("key_frame_interval"));
        }
        if !(1..=16).contains(&self.reference_frames) {
            return Err(EncodeError::InvalidSetting("reference_frames"));
        }
        if self.b_frames > 16 {
            return Err(EncodeError::InvalidSetting("b_frames"));
        }
        if self.speed > Settings::MAX_SPEED {
            return Err(EncodeError::InvalidSetting("speed"));
        }
        if self.threads == 0 {
            return Err(EncodeError::InvalidSetting("threads"));
        }
        Ok(())
    }

    /// Whether all macroblocks of a picture have the same quantizer.
    fn is_even(&self) -> bool {
        matches!(self.rate_control, RateControl::Quantizer(_))
    }

    /// Whether errors in fine detail count less than others.
    fn weighs_detail(&self) -> bool {
        self.frequency_weighting && !self.is_even()
    }
}

/// A picture to encode: 8-bit samples in the order Y, Cb, Cr. Cb and Cr have half as
/// many columns and rows as Y.
#[derive(Debug, Clone, Copy)]
pub struct Image<'a> {
    /// The samples of each plane, in rows from top to bottom.
    pub planes: [&'a [u8]; 3],
    /// How far apart the rows of each plane start.
    pub strides: [usize; 3],
}

impl<'a> Image<'a> {
    /// An image whose planes follow each other without any padding.
    pub fn from_i420(data: &'a [u8], width: usize, height: usize) -> Result<Self, EncodeError> {
        let columns = width.div_ceil(2);
        let sizes = (width.checked_mul(height)).zip(columns.checked_mul(height.div_ceil(2)));
        let split = sizes.and_then(|(luma, chroma)| {
            let (y, rest) = data.split_at_checked(luma)?;
            let (cb, rest) = rest.split_at_checked(chroma)?;
            Some([y, cb, rest.get(..chroma)?])
        });
        Ok(Image {
            planes: split.ok_or(EncodeError::ImageTooSmall)?,
            strides: [width, columns, columns],
        })
    }

    /// Copies the planes and repeats the last column and row until they consist of
    /// whole macroblocks.
    fn to_macroblocks(self, width: usize, height: usize) -> Result<[Vec<u8>; 3], EncodeError> {
        let mut planes = [const { Vec::new() }; 3];
        for (plane, out) in planes.iter_mut().enumerate() {
            let shift = usize::from(plane > 0);
            let (columns, rows) = (width >> shift, height >> shift);
            let [full_columns, full_rows] =
                [width, height].map(|size| size.next_multiple_of(16) >> shift);
            let (samples, stride) = (self.planes[plane], self.strides[plane]);
            // The last row can end without padding.
            let needed = (rows - 1).checked_mul(stride);
            let needed = needed.and_then(|size| size.checked_add(columns));
            if stride < columns || needed.is_none_or(|needed| samples.len() < needed) {
                return Err(EncodeError::ImageTooSmall);
            }
            out.reserve_exact(full_columns * full_rows);
            for y in 0..full_rows {
                let row = &samples[y.min(rows - 1) * stride..][..columns];
                out.extend_from_slice(row);
                out.resize((y + 1) * full_columns, row[columns - 1]);
            }
        }
        Ok(planes)
    }
}

/// An encoded frame.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Packet {
    /// NAL units, see [`StreamFormat`].
    pub data: Vec<u8>,
    /// What came with the image.
    pub timestamp: i64,
    /// When to decode it, which files have to tell if there are B-frames. It is never
    /// after `timestamp` and always after that of the packet before, as long as the
    /// timestamps of the images increase. That of the first packets is below the
    /// timestamp of the first image.
    pub decoding_timestamp: i64,
    /// Whether decoding can start here.
    pub is_key_frame: bool,
    /// Whether no other frame needs this one, so that slow players can skip it.
    pub is_discardable: bool,
}

/// Finds out when to decode each packet.
#[derive(Default)]
struct DecodingTimes {
    /// The timestamps of images that did not serve for this yet.
    timestamps: VecDeque<i64>,
    /// The time for the next packet before the first image, and how far they are apart.
    early: Option<(i64, i64)>,
    /// How many packets there were, up to the number of those.
    count: u32,
}

impl DecodingTimes {
    /// `reordered` is how many frames can come before one that is shown before them.
    /// There has to be an image for each packet.
    fn next(&mut self, reordered: u32) -> i64 {
        if self.count == reordered {
            return self.timestamps.pop_front().unwrap_or(0);
        }
        // The times are those of the images, but later by that many packets. Those before
        // them go on in the same way.
        let (time, step) = self.early.unwrap_or_else(|| {
            let last = self.timestamps.len().saturating_sub(1);
            let last = last.min(reordered as usize);
            let [first, last] =
                [0, last].map(|i| (self.timestamps.get(i).copied().unwrap_or(0), i));
            let step = last.0.saturating_sub(first.0) / (last.1 as i64).max(1);
            let step = step.max(1);
            (
                first
                    .0
                    .saturating_sub(step.saturating_mul(reordered.into())),
                step,
            )
        });
        self.early = Some((time.saturating_add(step), step));
        self.count += 1;
        time
    }
}

/// A picture that later ones can be predicted from.
struct Kept {
    origin: Origin,
    /// See [`SliceStart::frame_number`].
    frame_number: u32,
    /// Of the image it was made from.
    brightness: Brightness,
}

/// Encodes images one after the other.
///
/// Packets come later than their images if there are B-frames, and in the order in
/// which decoders need them instead of that in which frames are shown. So
/// [`Encoder::next_packet`] has to be called until it returns `None`.
pub struct Encoder {
    settings: Settings,
    headers: Headers,
    /// What the decoder will make of the headers.
    sps: Arc<Sps>,
    pps: Pps,
    /// See [`Input::sps`].
    sps_of_two_rows: Arc<Sps>,
    scale: Arc<LevelScale>,
    quantizers: Arc<Vec<[Quantizer; 2]>>,
    /// The threads besides the one that calls, if there are any.
    pool: Option<Pool<job::Task>>,
    rate: Rate,
    /// How many images there are so far.
    total: usize,
    background: Background,
    is_odd_idr: bool,
    /// The reference pictures that the decoder has, in decoding order.
    kept: Vec<Kept>,
    /// That of the next picture, see [`SliceStart::frame_number`].
    frame_number: u32,
    /// For the next picture.
    next_id: u32,
    packets: VecDeque<Packet>,
    decoding_times: DecodingTimes,
    effort: Effort,
    /// What a first pass has found out so far.
    measured: Option<Vec<Measured>>,
    /// For the second pass.
    roles: Option<Vec<Role>>,
    /// All pictures as they should come out of the decoder, by their timestamps.
    #[cfg(test)]
    results: std::collections::HashMap<i64, View>,
}

impl fmt::Debug for Encoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Encoder")
            .field("settings", &self.settings)
            .field("images", &self.total)
            .finish_non_exhaustive()
    }
}

impl Encoder {
    /// Prepares for a video. All its images have to have the size in the settings.
    pub fn new(settings: Settings) -> Result<Encoder, EncodeError> {
        settings.check()?;
        let headers = Headers::new(&settings)?;
        let sps = Sps::parse(&headers.sps).expect("the encoder writes valid headers");
        let pps = Pps::parse(&headers.pps, |_| 1).expect("the encoder writes valid headers");
        let scale = LevelScale::new(None, pps.scaling_matrix.as_ref(), false);
        let effort = EFFORTS[usize::from(settings.speed)];
        let threads = settings.threads.min(MOST_THREADS);
        let sps_of_two_rows = Sps {
            pic_height_in_map_units: 2,
            ..sps.clone()
        };
        let size = [settings.width, settings.height].map(|size| size.div_ceil(16));
        let lookahead = Lookahead::new(
            size.into(),
            headers.b_frames,
            headers.b_levels,
            settings.lookahead > 0,
            effort.compares_groups && settings.key_frame_interval > 1,
        );
        let needed = usize::from(settings.lookahead).max(headers.b_frames);
        let cleans = match settings.denoise && settings.lookahead > 0 && !settings.is_even() {
            true => effort.cleans,
            false => &[],
        };
        let planner = Planner::new(lookahead, needed, settings.key_frame_interval, cleans);
        // The next group of pictures is planned while the last one is encoded.
        let delay = match threads > 1 && settings.lookahead > 0 {
            true => headers.b_frames + 1,
            false => 0,
        };
        let masks = settings.masking && !settings.is_even();
        Ok(Encoder {
            quantizers: Arc::new(all_quantizers(&scale, settings.weighs_detail())),
            rate: Rate::new(&settings),
            background: Background::new(planner, delay, size.into(), masks),
            settings,
            headers,
            sps: Arc::new(sps),
            pps,
            sps_of_two_rows: Arc::new(sps_of_two_rows),
            scale: Arc::new(scale),
            pool: (threads > 1).then(|| Pool::new(threads - 1)),
            total: 0,
            is_odd_idr: false,
            kept: Vec::new(),
            frame_number: 0,
            next_id: 0,
            packets: VecDeque::new(),
            decoding_times: DecodingTimes::default(),
            effort,
            measured: None,
            roles: None,
            #[cfg(test)]
            results: Default::default(),
        })
    }

    /// Prepares the second of two passes, in which the video reaches
    /// [`RateControl::Bitrate`] with about the same quality everywhere. The images have to
    /// be those of the [`FirstPass`]. So do the settings for their size, the lookahead,
    /// key frames and B-frames.
    pub fn with_analysis(settings: Settings, analysis: &Analysis) -> Result<Encoder, EncodeError> {
        settings.check()?;
        let rate = Rate::with_analysis(&settings, analysis)?;
        let mut encoder = Encoder::new(settings)?;
        encoder.rate = rate;
        encoder.roles = Some(analysis.roles());
        Ok(encoder)
    }

    /// What files have to tell decoders before the first packet, if the stream has
    /// [`StreamFormat::Lengths`]: the contents of the `avcC` box in MP4, or of
    /// `CodecPrivate` in MKV (an `AVCDecoderConfigurationRecord`).
    pub fn config(&self) -> Vec<u8> {
        self.headers.config(self.settings.profile)
    }

    /// Takes the next image in the order in which they are shown. `timestamp` comes
    /// back with its packet, in any unit. It should be above that of the last image, but
    /// only [`Packet::decoding_timestamp`] depends on that.
    pub fn encode(&mut self, image: &Image, timestamp: i64) -> Result<(), EncodeError> {
        let Settings { width, height, .. } = self.settings;
        if !self.rate.knows(self.total) {
            return Err(EncodeError::OtherVideo);
        }
        let planes = image.to_macroblocks(width, height)?;
        let arrived = Arrived {
            planes: Arc::new(planes),
            timestamp,
            total: self.total,
            role: self.roles.as_ref().map(|roles| roles[self.total]),
        };
        self.decoding_times.timestamps.push_back(timestamp);
        self.total += 1;
        self.background.add(arrived, self.pool.as_ref());
        self.encode_planned();
        Ok(())
    }

    fn encode_planned(&mut self) {
        while let Some(picture) = self.background.next() {
            self.picture(&picture);
        }
    }

    /// The next packet of the stream, if there is one yet.
    pub fn next_packet(&mut self) -> Option<Packet> {
        self.packets.pop_front()
    }

    /// Completes the packets of all images so far. The next image starts with a key
    /// frame.
    pub fn flush(&mut self) {
        self.background.flush();
        self.encode_planned();
    }

    /// The pictures before the one with this place in the order, and those after it,
    /// each time the nearest first. There are at most as many as it can use.
    fn sides(&self, order: i32) -> [Vec<&Kept>; 2] {
        let most = self.headers.references as usize;
        [false, true].map(|is_after| {
            let kept = self.kept.iter();
            let mut side: Vec<&Kept> = kept
                .filter(|kept| (kept.origin.reference.poc > order) == is_after)
                .collect();
            side.sort_by_key(|kept| kept.origin.reference.poc.abs_diff(order));
            side.truncate(most);
            side
        })
    }

    /// The samples of a picture, with less noise if others are predicted from it.
    fn clean(&self, planned: &Planned, quantizer: f64) -> Arc<[Vec<u8>; 3]> {
        if planned.others.is_empty() {
            return planned.planes.clone();
        }
        let size = [self.settings.width, self.settings.height].map(|size| size.div_ceil(16));
        let step = 0.625 * exp2(quantizer as f32 / 6.0);
        let pool = self.pool.as_ref();
        clean(&planned.planes, &planned.others, size.into(), step, pool)
    }

    /// Encodes a picture and adds its packet.
    fn picture(&mut self, planned: &Planned) {
        let &Planned {
            role,
            order,
            brightness,
            ref expected,
            ..
        } = planned;
        if role == Role::Key {
            self.kept.clear();
            self.frame_number = 0;
        }
        let mut quantizer = self.rate.choose(expected);
        let source = self.clean(planned, quantizer);
        let sides = self.sides(order);
        let kind = match role {
            Role::Key => SliceKind::Key {
                is_odd: self.is_odd_idr,
            },
            Role::P => {
                let references = sides[0].iter();
                let references =
                    references.map(|kept| (&kept.origin.reference.view, &kept.brightness));
                let has_weights = self.settings.profile != Profile::Baseline;
                SliceKind::P {
                    references: sides[0].len() as u32,
                    first: self.changed_order(&sides[0]),
                    weights: has_weights.then(|| choose_weights(&source, &brightness, references)),
                }
            }
            Role::B | Role::BReference => SliceKind::B {
                references: [0, 1].map(|list| sides[list].len() as u32),
            },
        };
        let lists = match role {
            Role::Key => Default::default(),
            _ => sides.map(|side| side.iter().map(|kept| kept.origin.clone()).collect()),
        };
        // Decoders make room by dropping the picture that they decoded first. It is
        // better to drop the one that was shown first.
        let mut dropped = None;
        if role != Role::B && self.kept.len() == self.headers.kept as usize {
            let places = 0..self.kept.len();
            dropped = places.min_by_key(|&place| self.kept[place].origin.reference.poc);
        }
        let mut start = SliceStart {
            kind,
            frame_number: self.frame_number,
            order: order as u32,
            is_reference: role != Role::B,
            unused: (dropped.filter(|&place| place > 0)).map(|place| self.kept[place].frame_number),
            qp: 0,
            default_references: self.headers.references,
            has_cabac: self.headers.has_cabac,
        };

        let mut tries = 0;
        let (data, (shared, margins)) = loop {
            let base = quantizer as f32 + role_offset(role);
            let qp = |offset: f32| (base + offset).round().clamp(0.0, 51.0) as u8;
            let offsets = planned.offsets.iter();
            let qps: Arc<[u8]> = match self.settings.is_even() {
                true => offsets.map(|_| qp(0.0)).collect(),
                false => offsets.map(|&offset| qp(offset)).collect(),
            };
            let sum: usize = qps.iter().map(|&qp| usize::from(qp)).sum();
            start.qp = (sum / qps.len()) as u8;
            let mut data = Vec::new();
            let format = self.settings.stream_format;
            if role == Role::Key && format == StreamFormat::StartCodes {
                write_nal(&mut data, format, SPS_HEADER, &self.headers.sps);
                write_nal(&mut data, format, PPS_HEADER, &self.headers.pps);
            }
            let hints = &planned.hints;
            let result = self.slice((&source, hints), &start, &qps, &lists, &mut data);
            let bits = data.len() * 8;
            match self.rate.retry(expected, quantizer, bits, tries) {
                Some(coarser) => quantizer = coarser,
                None => break (data, result),
            }
            tries += 1;
        };
        self.rate.add(&expected[0], quantizer, data.len() * 8);
        if let Some(measured) = &mut self.measured {
            measured.push(Measured {
                number: expected[0].number,
                role,
                quantizer: quantizer as f32,
                bits: (data.len() * 8) as u32,
            });
        }
        if role == Role::Key {
            self.is_odd_idr = !self.is_odd_idr;
        }
        #[cfg(test)]
        self.results
            .insert(planned.timestamp, View::whole(shared.clone()));
        self.packets.push_back(Packet {
            data,
            timestamp: planned.timestamp,
            decoding_timestamp: self.decoding_times.next(self.headers.reordered()),
            is_key_frame: role == Role::Key,
            is_discardable: role == Role::B,
        });
        let Some(margins) = margins else {
            return;
        };
        if let Some(place) = dropped {
            self.kept.remove(place);
        }
        self.kept.push(Kept {
            origin: Origin {
                reference: Reference {
                    id: self.next_id,
                    view: View::whole(shared),
                    parity: None,
                    fields: None,
                    poc: order,
                    field_pocs: [order; 2],
                    is_long_term: false,
                    is_other_view: false,
                    damage: Damage::NONE,
                },
                margins: Arc::new(margins),
            },
            frame_number: self.frame_number,
            brightness,
        });
        self.next_id = self.next_id.wrapping_add(1);
        self.frame_number += 1;
    }

    /// The frame numbers that the decoder has to be told because its list for a
    /// P-frame, which starts with the picture that was decoded last, is not `wanted`.
    fn changed_order(&self, wanted: &[&Kept]) -> Vec<u32> {
        let wanted: Vec<u32> = wanted.iter().map(|kept| kept.frame_number).collect();
        // The others follow those that it is told in the usual order.
        let is_enough = |count: usize| {
            let usual = self.kept.iter().rev().map(|kept| kept.frame_number);
            let (first, rest) = wanted.split_at(count);
            let others = usual.filter(|number| !first.contains(number));
            others.zip(rest).all(|(usual, wanted)| usual == *wanted)
        };
        let count = (0..wanted.len()).find(|&count| is_enough(count));
        wanted[..count.unwrap_or(wanted.len())].to_vec()
    }

    /// Encodes a picture with these quantizers and adds its NAL unit to `data`. Returns what
    /// the decoder will make of it, with margins if others can be predicted from it.
    fn slice(
        &self,
        (source, hints): (&Arc<[Vec<u8>; 3]>, &Hints),
        start: &SliceStart,
        qps: &Arc<[u8]>,
        lists: &[Vec<Origin>; 2],
        data: &mut Vec<u8>,
    ) -> (Arc<SharedPicture>, Option<Margins>) {
        // The decoder's view of the picture, which deblocking needs.
        let nal = [&[start.nal_header()], &*start.write().finish()].concat();
        let nal = NalUnit::parse(&nal).expect("the encoder writes valid headers");
        let header = SliceHeader::parse(&nal, &self.sps, &self.pps);
        let (header, _) = header.expect("the encoder writes valid headers");
        let (_, trust) = Dpb::default().start_picture(&self.sps, &header, None, None);
        let order = start.order as i32;
        let order_count = OrderCount {
            top: order,
            bottom: order,
        };
        let references = [0, 1].map(|list: usize| {
            let origins = lists[list].iter();
            origins
                .map(|origin| Some(origin.reference.clone()))
                .collect()
        });
        let context = SliceContext::new(&self.sps, &self.pps, &header, references, order_count);
        let started = (order_count, trust);

        let has_8x8 = self.settings.profile == Profile::High;
        let mut raw = Vec::new();
        loop {
            let mut picture = Picture::new(self.sps.clone(), header.clone(), started, false);
            picture.add_slice(&header, &self.pps);
            let finisher = Finisher::new(picture, start.qp, start.is_reference);
            let input = Arc::new(Input {
                rows: self.settings.height.div_ceil(16),
                sps: self.sps_of_two_rows.clone(),
                header: header.clone(),
                started,
                source: source.clone(),
                context: context.clone(),
                references: lists.clone(),
                qps: qps.clone(),
                quantizers: self.quantizers.clone(),
                scale: self.scale.clone(),
                weighs_detail: self.settings.weighs_detail(),
                level: self.headers.level,
                has_8x8,
                has_cabac: self.headers.has_cabac,
                effort: self.effort,
                hints: hints.clone(),
                raw: raw.clone(),
            });
            let writer = start.write();
            let entropy = match self.headers.has_cabac {
                true => Entropy::Cabac(CabacEncoder::new(
                    writer.align_with_ones(),
                    slice_contexts(&header),
                )),
                false => Entropy::Cavlc(CavlcEncoder::new(writer, has_8x8)),
            };
            let writer = SliceWriter::new(input.clone(), entropy, start.qp);
            let (writer, finisher) = job::run(input, writer, finisher, self.pool.as_ref());
            match writer.finish() {
                Ok(bytes) => {
                    let format = self.settings.stream_format;
                    write_nal(data, format, start.nal_header(), &bytes);
                    return finisher.finish();
                }
                Err(too_large) => raw.extend(too_large),
            }
        }
    }
}
