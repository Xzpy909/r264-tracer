//! An H.264/AVC (ITU-T H.264 | ISO/IEC 14496-10) video decoder and encoder in safe Rust,
//! with no dependencies.
//!
//! Section and table numbers in the source refer to ITU-T Rec. H.264.
//!
//! # Status
//!
//! Decodes video of the Baseline, Extended, Main, High, High 10, High 4:2:2 and
//! High 4:4:4 Predictive profiles, with up to 14 bits per sample. Of 3D video in
//! the Stereo High and Multiview High profiles, all views are decoded on request,
//! see [`Decoder::decode_all_views`]. So are all layers of scalable video in the
//! Scalable Baseline and Scalable High profiles, see
//! [`Decoder::decode_all_layers`], and alpha planes, see
//! [`Decoder::decode_alpha`]. Most mixtures of features that no profile allows are
//! reported as [`Error::Unsupported`].
//!
//! # Features
//!
//! `unstable-encoder` adds the module `encoder`. It is unfinished, and its API can
//! change in any release.
//!
//! # Example
//!
//! ```no_run
//! use r264_tracer::{Decoder, nal};
//!
//! let stream = std::fs::read("clip.h264").unwrap();
//! let mut decoder = Decoder::new();
//! for unit in nal::annex_b_units(&stream) {
//!     // An error concerns this NAL unit only; decoding can go on after it.
//!     if let Err(error) = decoder.decode_nal(unit) {
//!         eprintln!("{error}");
//!     }
//!     while let Some(frame) = decoder.next_frame() {
//!         println!("{}x{}", frame.width(), frame.height());
//!     }
//! }
//! decoder.flush();
//! while let Some(frame) = decoder.next_frame() {
//!     println!("{}x{}", frame.width(), frame.height());
//! }
//! ```

mod bits;
mod cabac;
mod cabac_tables;
mod cavlc;
mod conceal;
mod deblock;
mod decoder;
mod dpb;
#[cfg(feature = "unstable-encoder")]
pub mod encoder;
mod error;
mod frame;
mod inter;
mod intra;
mod job;
mod layers;
mod macroblock;
mod motion;
pub mod nal;
mod neighbours;
mod partitions;
mod parts;
mod picture;
mod pool;
mod pps;
#[cfg(test)]
mod random_syntax;
mod recovery;
mod sample;
mod scaling;
mod sei;
mod shared;
mod slice;
mod slice_context;
mod slice_groups;
mod sps;
mod stream_info;
mod switching;
mod syntax;
mod transform;
mod views;

pub use decoder::Decoder;
pub use error::{Error, Result};
pub use frame::{Alpha, ChromaFormat, Frame, Scan};
pub use sei::SeiMessage;
pub use sps::ColourDescription;
pub use stream_info::StreamInfo;
