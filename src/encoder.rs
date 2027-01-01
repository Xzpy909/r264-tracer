//! An H.264 encoder. **Unfinished**: only there with the Cargo feature
//! `unstable-encoder`, and anything here can change in any release.
//!
//! It makes streams of the High profile from progressive 8-bit 4:2:0 video: key
//! frames, P-frames and B-frames, each a single slice, with a fixed quantizer. Every
//! key frame is an IDR picture with parameter sets before it, so that decoding can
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
mod weights;

use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;

use crate::dpb::{Dpb, OrderCount, Reference};
use crate::macroblock::slice_contexts;
use crate::nal::NalUnit;
use crate::picture::Picture;
use crate::pps::Pps;
use crate::recovery::Damage;
use crate::sample::Planes;
use crate::scaling::LevelScale;
use crate::shared::{SharedPicture, View};
use crate::slice::SliceHeader;
use crate::slice_context::SliceContext;
use crate::sps::Sps;
use crate::transform::chroma_qp;
use bits::write_nal;
use cabac::CabacEncoder;
use headers::{Headers, SliceKind, SliceStart};
use macroblock::PictureCoder;
use weights::{Brightness, choose_weights};

/// How much finer the quantizer of key frames is. All frames after them gain from
/// their quality.
const KEY_FRAME_BONUS: u8 = 3;

/// How much coarser that of B-frames is. Few frames or none are predicted from them.
const B_FRAME_MALUS: u8 = 2;

/// The same for those that others are predicted from.
const B_REFERENCE_MALUS: u8 = 1;

/// The place of a picture in the order in which they are shown has to fit into 31
/// bits, and each one counts twice.
const LONGEST_INTERVAL: u32 = 1 << 29;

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
    /// step of 6 makes differences twice as coarse. Key frames get a finer one and
    /// B-frames a coarser one.
    pub quantizer: u8,
    /// After how many frames the next key frame comes, which is where players can
    /// start. 1 makes every frame one.
    pub key_frame_interval: u32,
    /// From how many of the last frames each one can be predicted, 1 to 16. More
    /// take longer, and make files a bit smaller. Large pictures can have fewer than
    /// asked for, because decoders do not have room for more.
    pub reference_frames: u8,
    /// How many B-frames there are between two other frames, 0 to 16. They can be
    /// predicted from both sides, which makes files smaller, but the encoder has to
    /// wait for the frame after them. Very large pictures have none, because decoders
    /// do not have room for two references.
    pub b_frames: u8,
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
            b_frames: 3,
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
        if self.b_frames > 16 {
            return Err(EncodeError::InvalidSetting("b_frames"));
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

/// An image that waits for its turn.
struct Waiting {
    /// In whole macroblocks.
    planes: [Vec<u8>; 3],
    timestamp: i64,
    /// How many there are since the last key frame.
    number: u32,
}

/// A picture that later ones can be predicted from.
struct Kept {
    /// As the decoder will have it.
    reference: Reference,
    /// See [`SliceStart::frame_number`].
    frame_number: u32,
    /// Of the image it was made from.
    brightness: Brightness,
}

/// The part of a picture in the structure of the stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    Key,
    P,
    /// A B-frame that others are predicted from.
    BReference,
    B,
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
    scale: LevelScale,
    /// How many images there are since the last key frame. 0 for a key frame next.
    number: u32,
    is_odd_idr: bool,
    /// Images that are going to be B-frames before the next P-frame.
    waiting: Vec<Waiting>,
    /// The reference pictures that the decoder has, in decoding order.
    kept: Vec<Kept>,
    /// That of the next picture, see [`SliceStart::frame_number`].
    frame_number: u32,
    /// For the next picture.
    next_id: u32,
    packets: VecDeque<Packet>,
    /// All pictures as they should come out of the decoder, by their timestamps.
    #[cfg(test)]
    results: std::collections::HashMap<i64, View>,
}

impl fmt::Debug for Encoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Encoder")
            .field("settings", &self.settings)
            .field("number", &self.number)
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
            number: 0,
            is_odd_idr: false,
            waiting: Vec::new(),
            kept: Vec::new(),
            frame_number: 0,
            next_id: 0,
            packets: VecDeque::new(),
            #[cfg(test)]
            results: Default::default(),
        })
    }

    /// Takes the next image in the order in which they are shown. `timestamp` comes
    /// back with its packet and has no other use.
    pub fn encode(&mut self, image: &Image, timestamp: i64) -> Result<(), EncodeError> {
        let Settings { width, height, .. } = self.settings;
        let image = Waiting {
            planes: image.to_macroblocks(width, height)?,
            timestamp,
            number: self.number,
        };
        if self.number == 0 {
            self.encode_waiting();
            self.picture(&image, Role::Key);
        } else {
            self.waiting.push(image);
            if self.waiting.len() > self.headers.b_frames {
                self.encode_waiting();
            }
        }
        let interval = self.settings.key_frame_interval.min(LONGEST_INTERVAL);
        self.number = (self.number + 1) % interval;
        Ok(())
    }

    /// The next packet of the stream, if there is one yet.
    pub fn next_packet(&mut self) -> Option<Packet> {
        self.packets.pop_front()
    }

    /// Completes the packets of all images so far. The next image starts with a key
    /// frame.
    pub fn flush(&mut self) {
        self.encode_waiting();
        self.number = 0;
    }

    /// Encodes the last of the waiting images as a P-frame, and then the others as
    /// B-frames.
    fn encode_waiting(&mut self) {
        let images = std::mem::take(&mut self.waiting);
        if let [between @ .., last] = &*images {
            self.picture(last, Role::P);
            self.b_frames(between, self.headers.b_levels);
        }
    }

    /// Encodes the images between two reference pictures. The one in the middle can
    /// be a reference for the others, and so on for each half while there are
    /// `levels` left.
    fn b_frames(&mut self, images: &[Waiting], levels: u32) {
        if levels == 0 || images.len() < 3 {
            for image in images {
                self.picture(image, Role::B);
            }
            return;
        }
        let (before, rest) = images.split_at(images.len() / 2);
        if let [middle, after @ ..] = rest {
            self.picture(middle, Role::BReference);
            self.b_frames(before, levels - 1);
            self.b_frames(after, levels - 1);
        }
    }

    /// The pictures before the one with this place in the order, and those after it,
    /// each time the nearest first. There are at most as many as it can use.
    fn sides(&self, order: i32) -> [Vec<&Kept>; 2] {
        let most = self.headers.references as usize;
        [false, true].map(|is_after| {
            let kept = self.kept.iter();
            let mut side: Vec<&Kept> = kept
                .filter(|kept| (kept.reference.poc > order) == is_after)
                .collect();
            side.sort_by_key(|kept| kept.reference.poc.abs_diff(order));
            side.truncate(most);
            side
        })
    }

    /// Encodes an image and adds its packet.
    fn picture(&mut self, image: &Waiting, role: Role) {
        let quantizer = self.settings.quantizer;
        if role == Role::Key {
            self.kept.clear();
            self.frame_number = 0;
        }
        let order = 2 * image.number as i32;
        let brightness = Brightness::of(&image.planes);
        let sides = self.sides(order);
        let (kind, qp) = match role {
            Role::Key => {
                let is_odd = self.is_odd_idr;
                let qp = quantizer.saturating_sub(KEY_FRAME_BONUS);
                (SliceKind::Key { is_odd }, qp)
            }
            Role::P => {
                let references = sides[0].iter();
                let kind = SliceKind::P {
                    references: sides[0].len() as u32,
                    first: self.changed_order(&sides[0]),
                    weights: choose_weights(
                        &image.planes,
                        &brightness,
                        references.map(|kept| (&kept.reference.view, &kept.brightness)),
                    ),
                };
                (kind, quantizer)
            }
            Role::B | Role::BReference => {
                let malus = match role {
                    Role::B => B_FRAME_MALUS,
                    _ => B_REFERENCE_MALUS,
                };
                let references = [0, 1].map(|list| sides[list].len() as u32);
                (SliceKind::B { references }, (quantizer + malus).min(51))
            }
        };
        let lists = match role {
            Role::Key => Default::default(),
            _ => sides.map(|side| side.iter().map(|kept| kept.reference.clone()).collect()),
        };
        // Decoders make room by dropping the picture that they decoded first. It is
        // better to drop the one that was shown first.
        let mut dropped = None;
        if role != Role::B && self.kept.len() == self.headers.kept as usize {
            let places = 0..self.kept.len();
            dropped = places.min_by_key(|&place| self.kept[place].reference.poc);
        }
        let start = SliceStart {
            kind,
            frame_number: self.frame_number,
            order: order as u32,
            is_reference: role != Role::B,
            unused: (dropped.filter(|&place| place > 0)).map(|place| self.kept[place].frame_number),
            qp,
            default_references: self.headers.references,
        };

        let mut data = Vec::new();
        if role == Role::Key {
            self.is_odd_idr = !self.is_odd_idr;
            write_nal(&mut data, 0x67, &self.headers.sps);
            write_nal(&mut data, 0x68, &self.headers.pps);
        }
        let shared = self.slice(&image.planes, &start, &lists, &mut data);
        #[cfg(test)]
        self.results
            .insert(image.timestamp, View::whole(shared.clone()));
        self.packets.push_back(Packet {
            data,
            timestamp: image.timestamp,
            is_key_frame: role == Role::Key,
        });
        if role == Role::B {
            return;
        }
        if let Some(place) = dropped {
            self.kept.remove(place);
        }
        self.kept.push(Kept {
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
            frame_number: self.frame_number,
            brightness,
        });
        self.next_id = self.next_id.wrapping_add(1);
        self.frame_number += 1;
    }

    /// The frame numbers that the decoder has to be told because its list for a
    /// P-frame, which starts with the picture that was decoded last, is not `wanted`.
    fn changed_order(&self, wanted: &[&Kept]) -> Vec<u32> {
        let wanted = wanted.iter().map(|kept| kept.frame_number);
        let usual = self.kept.iter().rev().map(|kept| kept.frame_number);
        let last = (wanted.clone().zip(usual)).rposition(|(wanted, usual)| wanted != usual);
        wanted.take(last.map_or(0, |last| last + 1)).collect()
    }

    /// Encodes a picture, which is given in whole macroblocks, and adds its NAL unit
    /// to `data`. Returns what the decoder will make of it.
    fn slice(
        &self,
        source: &[Vec<u8>; 3],
        start: &SliceStart,
        lists: &[Vec<Reference>; 2],
        data: &mut Vec<u8>,
    ) -> Arc<SharedPicture> {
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
        let references = [0, 1].map(|list: usize| lists[list].iter().cloned().map(Some).collect());
        let context = SliceContext::new(&self.sps, &self.pps, &header, references, order_count);
        let started = (order_count, trust);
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
            context,
            references: lists,
            cabac: CabacEncoder::new(bytes, slice_contexts(&header)),
            slice,
            qp: [start.qp, chroma_qp(start.qp as i8, 0, 8) as u8],
            scale: &self.scale,
            level: self.headers.level,
            vectors_before: 0,
        };
        coder.run();
        let PictureCoder {
            planes,
            mut picture,
            cabac,
            ..
        } = coder;
        write_nal(data, start.nal_header(), &cabac.finish());

        picture.planes = Planes::Eight(planes);
        let shared = picture.shared();
        // This deblocks it.
        picture.finish(&[]);
        shared
    }
}
