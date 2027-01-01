//! An H.264 encoder. **Unfinished**: only there with the Cargo feature
//! `unstable-encoder`, and anything here can change in any release.
//!
//! It makes streams of the High profile from progressive 8-bit 4:2:0 video: key
//! frames and P frames, each a single slice, with a fixed quantizer. Every key
//! frame is an IDR picture with parameter sets before it, so that decoding can
//! start there.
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

mod bits;
mod cabac;
mod cost;
mod headers;
mod macroblock;
mod quantize;
mod search;
mod syntax;
#[cfg(test)]
mod tests;

use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;

use crate::dpb::Dpb;
use crate::macroblock::slice_contexts;
use crate::nal::NalUnit;
use crate::picture::Picture;
use crate::pps::Pps;
use crate::sample::Planes;
use crate::scaling::LevelScale;
use crate::shared::View;
use crate::slice::SliceHeader;
use crate::sps::Sps;
use crate::transform::chroma_qp;
use bits::write_nal;
use cabac::CabacEncoder;
use headers::{Headers, SliceStart};
use macroblock::{PictureCoder, Reference};

/// How much finer the quantizer of key frames is. All frames after them gain from
/// their quality.
const KEY_FRAME_BONUS: u8 = 3;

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
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EncodeError::OddSize => f.write_str("width and height have to be even and not zero"),
            EncodeError::TooLarge => f.write_str("size or frame rate is too large"),
            EncodeError::InvalidSetting(what) => write!(f, "invalid setting: {what}"),
            EncodeError::ImageTooSmall => f.write_str("a plane of the image is too small"),
        }
    }
}

impl std::error::Error for EncodeError {}

/// What to encode and how.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Settings {
    /// In luma samples. It has to be even.
    pub width: usize,
    /// In luma samples. It has to be even.
    pub height: usize,
    /// Frames in a number of seconds, such as (30000, 1001) for 29.97 per second.
    /// The stream then says so, and decoders can tell whether they are fast enough.
    pub frame_rate: Option<(u32, u32)>,
    /// The quantizer, from 0 for the best quality to 51 for the smallest files. Each
    /// step of 6 makes differences twice as coarse. Key frames get a finer one.
    pub quantizer: u8,
    /// After how many frames the next key frame comes, which is where players can
    /// start. 1 makes every frame one.
    pub key_frame_interval: u32,
    /// From how many of the last frames each one can be predicted, 1 to 16. More
    /// take longer, and make files a bit smaller. Large pictures can have fewer than
    /// asked for, because decoders do not have room for more.
    pub reference_frames: u8,
}

impl Settings {
    /// The usual settings for a size in luma samples.
    pub fn new(width: usize, height: usize) -> Settings {
        Settings {
            width,
            height,
            frame_rate: None,
            quantizer: 23,
            key_frame_interval: 250,
            reference_frames: 3,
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
        if self.quantizer > 51 {
            return Err(EncodeError::InvalidSetting("quantizer"));
        }
        if self.key_frame_interval == 0 {
            return Err(EncodeError::InvalidSetting("key_frame_interval"));
        }
        if !(1..=16).contains(&self.reference_frames) {
            return Err(EncodeError::InvalidSetting("reference_frames"));
        }
        Ok(())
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
    /// NAL units with start codes (Annex B). Those of all packets in a row are a
    /// complete stream.
    pub data: Vec<u8>,
    /// What came with the image.
    pub timestamp: i64,
    /// Whether decoding can start here.
    pub is_key_frame: bool,
}

/// Encodes images one after the other.
///
/// Packets can come later than their images, and in another order once there are
/// B-frames, so [`Encoder::next_packet`] has to be called until it returns `None`.
pub struct Encoder {
    settings: Settings,
    headers: Headers,
    /// What the decoder will make of the headers.
    sps: Arc<Sps>,
    pps: Pps,
    scale: LevelScale,
    /// How many frames there are since the last key frame. 0 for a key frame next.
    frame_number: u32,
    is_odd_idr: bool,
    /// The last pictures as the decoder will have them, the latest first.
    references: Vec<Reference>,
    /// For the next one.
    next_id: u32,
    packets: VecDeque<Packet>,
}

impl fmt::Debug for Encoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Encoder")
            .field("settings", &self.settings)
            .field("frame_number", &self.frame_number)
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
        Ok(Encoder {
            settings,
            headers,
            sps: Arc::new(sps),
            pps,
            scale: LevelScale::new(None, None, false),
            frame_number: 0,
            is_odd_idr: false,
            references: Vec::new(),
            next_id: 0,
            packets: VecDeque::new(),
        })
    }

    /// Takes the next image in the order in which they are shown. `timestamp` comes
    /// back with its packet and has no other use.
    pub fn encode(&mut self, image: &Image, timestamp: i64) -> Result<(), EncodeError> {
        let Settings { width, height, .. } = self.settings;
        let source = image.to_macroblocks(width, height)?;
        let is_key_frame = self.frame_number == 0;
        let data = self.picture(&source);
        self.packets.push_back(Packet {
            data,
            timestamp,
            is_key_frame,
        });
        self.frame_number = (self.frame_number + 1) % self.settings.key_frame_interval;
        Ok(())
    }

    /// The next packet of the stream, if there is one yet.
    pub fn next_packet(&mut self) -> Option<Packet> {
        self.packets.pop_front()
    }

    /// Completes the packets of all images so far. The next image starts with a key
    /// frame.
    pub fn flush(&mut self) {
        self.frame_number = 0;
    }

    /// Encodes the next picture, which is given in whole macroblocks.
    fn picture(&mut self, source: &[Vec<u8>; 3]) -> Vec<u8> {
        let is_key_frame = self.frame_number == 0;
        let quantizer = self.settings.quantizer;
        if is_key_frame {
            self.references.clear();
        }
        let start = SliceStart {
            frame_number: self.frame_number,
            is_odd_idr: self.is_odd_idr,
            qp: match is_key_frame {
                true => quantizer.saturating_sub(KEY_FRAME_BONUS),
                false => quantizer,
            },
            references: self.references.len() as u32,
            default_references: self.headers.references,
        };
        let mut data = Vec::new();
        if is_key_frame {
            self.is_odd_idr = !self.is_odd_idr;
            write_nal(&mut data, 0x67, &self.headers.sps);
            write_nal(&mut data, 0x68, &self.headers.pps);
        }

        // The decoder's view of the picture, which deblocking needs.
        let nal = [&[start.nal_header()], &*start.write().finish()].concat();
        let nal = NalUnit::parse(&nal).expect("the encoder writes valid headers");
        let header = SliceHeader::parse(&nal, &self.sps, &self.pps);
        let (header, _) = header.expect("the encoder writes valid headers");
        let started = Dpb::default().start_picture(&self.sps, &header, None, None);
        let mut picture = Picture::new(self.sps.clone(), header.clone(), started, false);
        let slice = picture.add_slice(&header, &self.pps);
        let empty = Planes::Eight(Default::default());
        let Planes::Eight(planes) = std::mem::replace(&mut picture.planes, empty) else {
            unreachable!("the encoder only makes 8-bit pictures");
        };

        let bytes = start.write().align_with_ones();
        let mut coder = PictureCoder {
            source,
            planes,
            picture,
            references: &self.references,
            cabac: CabacEncoder::new(bytes, slice_contexts(&header)),
            slice,
            qp: [start.qp, chroma_qp(start.qp as i8, 0, 8) as u8],
            scale: &self.scale,
            vertical_range: self.headers.level.vertical_range,
        };
        coder.run();
        let PictureCoder {
            planes,
            mut picture,
            cabac,
            ..
        } = coder;
        write_nal(&mut data, start.nal_header(), &cabac.finish());

        picture.planes = Planes::Eight(planes);
        let shared = picture.shared();
        // This deblocks it.
        picture.finish(&[]);
        let most = self.headers.references as usize;
        self.references.truncate(most - 1);
        let reference = Reference {
            view: View::whole(shared),
            id: self.next_id,
        };
        self.references.insert(0, reference);
        self.next_id = self.next_id.wrapping_add(1);
        data
    }
}
