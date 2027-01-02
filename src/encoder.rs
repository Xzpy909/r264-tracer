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
mod references;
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
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};

use crate::pool::Pool;
use crate::pps::Pps;
use crate::scaling::LevelScale;
use crate::sps::{ColourDescription, Sps};
use effort::{EFFORTS, Effort};
use headers::Headers;
use job::{Job, Task};
use lookahead::{Lookahead, Role};
use passes::Measured;
pub use passes::{Analysis, FirstPass};
use planner::{Arrived, Background, Planned, Planner};
use quantize::{Quantizer, all_quantizers};
use rate::{LARGEST, Rate};
use references::References;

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

/// More would take much memory for pictures that mostly wait for each other.
const MOST_THREADS: usize = 64;

/// How many more pictures than threads are at work with several threads. Some of them always
/// wait for others.
const MORE_PICTURES: usize = 8;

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
    /// get more bits than others, and short videos can miss the bit rate by some percent.
    /// This needs [`Settings::frame_rate`]. With a [`FirstPass`] the quality is about the
    /// same everywhere.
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
    /// 1, only the one that calls does all the work. The stream does not depend on this.
    ///
    /// Each thread encodes a picture of its own, and some more are at work that wait for
    /// others. So with more than one thread, packets come later, by up to `threads` +
    /// [`Settings::b_frames`] + 9 images. Each picture at work also takes about four times as
    /// much memory as its image.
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

/// What does not change during a video.
struct Common {
    settings: Settings,
    headers: Headers,
    /// Width and height in macroblocks.
    size: (usize, usize),
    /// What the decoder will make of the headers.
    sps: Arc<Sps>,
    pps: Pps,
    /// See [`Input::sps`](row::Input::sps).
    sps_of_two_rows: Arc<Sps>,
    /// What the decoder multiplies levels with.
    scale: LevelScale,
    /// See [`all_quantizers`].
    quantizers: Vec<[Quantizer; 2]>,
    effort: Effort,
}

impl Common {
    fn new(settings: Settings, effort: Effort) -> Result<Common, EncodeError> {
        let headers = Headers::new(&settings)?;
        let sps = Sps::parse(&headers.sps).expect("the encoder writes valid headers");
        let pps = Pps::parse(&headers.pps, |_| 1).expect("the encoder writes valid headers");
        let scale = LevelScale::new(None, pps.scaling_matrix.as_ref(), false);
        let sps_of_two_rows = Sps {
            pic_height_in_map_units: 2,
            ..sps.clone()
        };
        Ok(Common {
            size: (settings.width.div_ceil(16), settings.height.div_ceil(16)),
            quantizers: all_quantizers(&scale, settings.weighs_detail()),
            settings,
            headers,
            sps: Arc::new(sps),
            pps,
            sps_of_two_rows: Arc::new(sps_of_two_rows),
            scale,
            effort,
        })
    }
}

/// A picture that is being encoded.
struct Started {
    planned: Arc<Planned>,
    quantizer: f64,
    /// From before it.
    references: References,
    /// Gets the data of its packet.
    result: Receiver<Option<Vec<u8>>>,
    is_cancelled: Arc<AtomicBool>,
}

impl Drop for Started {
    /// Nobody needs the picture any more, unless it is complete already.
    fn drop(&mut self) {
        self.is_cancelled.store(true, Ordering::Relaxed);
    }
}

/// Encodes images one after the other.
///
/// Packets come later than their images if there are B-frames, and in the order in
/// which decoders need them instead of that in which frames are shown. So
/// [`Encoder::next_packet`] has to be called until it returns `None`.
pub struct Encoder {
    common: Arc<Common>,
    rate: Rate,
    /// How many images there are so far.
    total: usize,
    background: Background,
    /// Before the next picture that is started.
    references: References,
    /// In decoding order.
    started: VecDeque<Started>,
    /// How many there can be while there are more images, and how many there were.
    most_started: usize,
    count: u64,
    /// The threads that do the work, unless the one that calls does it alone. They have to go
    /// after all that could keep them busy.
    pool: Option<Pool<Task>>,
    packets: VecDeque<Packet>,
    decoding_times: DecodingTimes,
    /// What a first pass has found out so far.
    measured: Option<Vec<Measured>>,
    /// For the second pass.
    roles: Option<Vec<Role>>,
    /// All pictures as they should come out of the decoder, by their timestamps.
    #[cfg(test)]
    results: std::collections::HashMap<i64, row::Origin>,
}

impl fmt::Debug for Encoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Encoder")
            .field("settings", &self.common.settings)
            .field("images", &self.total)
            .finish_non_exhaustive()
    }
}

impl Encoder {
    /// Prepares for a video. All its images have to have the size in the settings.
    pub fn new(settings: Settings) -> Result<Encoder, EncodeError> {
        settings.check()?;
        let rate = Rate::new(&settings, LARGEST);
        let effort = EFFORTS[usize::from(settings.speed)];
        Encoder::with(settings, rate, effort)
    }

    /// Prepares the second of two passes, in which the video reaches
    /// [`RateControl::Bitrate`] with about the same quality everywhere. The images have to
    /// be those of the [`FirstPass`]. So do the settings for their size, the lookahead,
    /// key frames and B-frames.
    pub fn with_analysis(settings: Settings, analysis: &Analysis) -> Result<Encoder, EncodeError> {
        settings.check()?;
        let rate = Rate::with_analysis(&settings, analysis)?;
        let effort = EFFORTS[usize::from(settings.speed)];
        let mut encoder = Encoder::with(settings, rate, effort)?;
        encoder.roles = Some(analysis.roles());
        Ok(encoder)
    }

    /// The settings have to be valid.
    fn with(settings: Settings, rate: Rate, effort: Effort) -> Result<Encoder, EncodeError> {
        let common = Common::new(settings, effort)?;
        let (settings, headers) = (&common.settings, &common.headers);
        // The next group of pictures is planned while the last one is encoded.
        let threads = settings.threads.min(MOST_THREADS);
        let (delay, most_started) = match (threads, settings.lookahead) {
            (1, _) => (0, 0),
            (_, 0) => (0, threads + MORE_PICTURES),
            (_, _) => (headers.b_frames + 1, threads + MORE_PICTURES),
        };
        // Each picture has a thread, and so does each image that is not planned yet.
        let others = MORE_PICTURES + delay + 1;
        let pool = (threads > 1).then(|| Pool::with_others(threads, others));
        let lookahead = Lookahead::new(
            common.size,
            headers.b_frames,
            headers.b_levels,
            settings.lookahead > 0,
            effort.compares_groups && settings.key_frame_interval > 1,
            pool.as_ref().and_then(Pool::entrance),
        );
        let needed = usize::from(settings.lookahead).max(headers.b_frames);
        let cleans = match settings.denoise && settings.lookahead > 0 && !settings.is_even() {
            true => effort.cleans,
            false => &[],
        };
        let planner = Planner::new(lookahead, needed, settings.key_frame_interval, cleans);
        let masks = settings.masking && !settings.is_even();
        Ok(Encoder {
            rate,
            total: 0,
            background: Background::new(planner, delay, common.size, masks),
            references: References::default(),
            started: VecDeque::new(),
            most_started,
            count: 0,
            pool,
            packets: VecDeque::new(),
            decoding_times: DecodingTimes::default(),
            measured: None,
            roles: None,
            #[cfg(test)]
            results: Default::default(),
            common: Arc::new(common),
        })
    }

    /// What files have to tell decoders before the first packet, if the stream has
    /// [`StreamFormat::Lengths`]: the contents of the `avcC` box in MP4, or of
    /// `CodecPrivate` in MKV (an `AVCDecoderConfigurationRecord`).
    pub fn config(&self) -> Vec<u8> {
        self.common.headers.config(self.common.settings.profile)
    }

    /// Takes the next image in the order in which they are shown. `timestamp` comes
    /// back with its packet, in any unit. It should be above that of the last image, but
    /// only [`Packet::decoding_timestamp`] depends on that.
    pub fn encode(&mut self, image: &Image, timestamp: i64) -> Result<(), EncodeError> {
        let Settings { width, height, .. } = self.common.settings;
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

    /// The next packet of the stream, if there is one yet.
    pub fn next_packet(&mut self) -> Option<Packet> {
        self.packets.pop_front()
    }

    /// Completes the packets of all images so far. The next image starts with a key
    /// frame.
    pub fn flush(&mut self) {
        self.background.flush();
        self.encode_planned();
        self.finish_until(0);
    }

    /// Starts with the pictures that are planned, and waits for others while all threads have
    /// something to do.
    fn encode_planned(&mut self) {
        while let Some(planned) = self.background.next() {
            self.finish_until(self.rate.most_open());
            let quantizer = self.rate.choose(&planned.expected);
            self.start(Arc::new(planned), quantizer);
            self.finish_until(self.most_started);
        }
    }

    /// Starts with the picture that is next in decoding order.
    fn start(&mut self, planned: Arc<Planned>, quantizer: f64) {
        let role = planned.role;
        let references = self.references.clone();
        let ties = self.references.add(&planned, &self.common);
        #[cfg(test)]
        self.results.insert(planned.timestamp, ties.result.clone());
        let is_cancelled = Arc::new(AtomicBool::new(false));
        let job = Job {
            common: self.common.clone(),
            planned: planned.clone(),
            quantizer,
            ties,
            is_cancelled: is_cancelled.clone(),
        };
        let (sender, result) = mpsc::channel();
        let task = move || {
            // If nobody waits for it any more, it does not matter.
            let _ = sender.send(job.run());
        };
        match &self.pool {
            Some(pool) => pool.submit(Task::picture(self.count, role, task)),
            None => task(),
        }
        self.count += 1;
        self.started.push_back(Started {
            planned,
            quantizer,
            references,
            result,
            is_cancelled,
        });
    }

    /// Waits for the pictures that were started first until only some are left.
    fn finish_until(&mut self, count: usize) {
        while self.started.len() > count {
            let first = &self.started[0];
            let data = first.result.recv().ok().flatten();
            let data = data.expect("a thread of the encoder has failed");
            let bits = data.len() * 8;
            match self.rate.finish(&first.planned.expected, bits) {
                Some(coarser) => self.start_again(coarser),
                None => self.finish_first(data),
            }
        }
    }

    /// Goes back to the picture that was started first, with a coarser quantizer.
    fn start_again(&mut self, coarser: f64) {
        let started = std::mem::take(&mut self.started);
        self.references = started[0].references.clone();
        // The others depend on it.
        let all: Vec<_> = started.iter().map(|one| one.planned.clone()).collect();
        drop(started);
        for (i, planned) in all.into_iter().enumerate() {
            let quantizer = match i {
                0 => coarser,
                _ => self.rate.choose(&planned.expected),
            };
            self.start(planned, quantizer);
        }
    }

    /// Adds the packet of the picture that was started first.
    fn finish_first(&mut self, data: Vec<u8>) {
        let Some(first) = self.started.pop_front() else {
            return;
        };
        let role = first.planned.role;
        if let Some(measured) = &mut self.measured {
            measured.push(Measured {
                number: first.planned.expected[0].number,
                role,
                quantizer: first.quantizer as f32,
                bits: (data.len() * 8) as u32,
            });
        }
        let reordered = self.common.headers.reordered();
        self.packets.push_back(Packet {
            data,
            timestamp: first.planned.timestamp,
            decoding_timestamp: self.decoding_times.next(reordered),
            is_key_frame: role == Role::Key,
            is_discardable: role == Role::B,
        });
    }
}
