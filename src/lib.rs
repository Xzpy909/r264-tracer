//! An H.264/AVC (ITU-T H.264 | ISO/IEC 14496-10) video decoder in safe Rust,
//! with no dependencies.
//!
//! Section and table numbers in the source refer to ITU-T Rec. H.264.
//!
//! # Status
//!
//! Decodes video of the Baseline, Main, High, High 10 and High 4:2:2 profiles,
//! and of the High 4:4:4 Predictive profile: 4:4:4 chroma, RGB, lossless video
//! and up to 14 bits per sample, but no separately coded colour planes. Of 3D
//! video in the Stereo High and Multiview High profiles, all views are decoded
//! on request, see [`Decoder::decode_all_views`]. So are all layers of scalable
//! video in the Scalable Baseline and Scalable High profiles, see
//! [`Decoder::decode_all_layers`].
//! Everything else is reported as [`Error::Unsupported`]; see the README for
//! the plan.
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
mod picture;
pub mod pps;
#[cfg(test)]
mod random_syntax;
mod recovery;
mod sample;
mod scaling;
mod sei;
mod shared;
pub mod slice;
mod slice_context;
mod slice_groups;
pub mod sps;
mod syntax;
mod transform;
mod views;

pub use bits::BitReader;
pub use decoder::Decoder;
pub use error::{Error, Result};
pub use frame::{ChromaFormat, Frame, Scan};
pub use sei::SeiMessage;
pub use sps::ColourDescription;
