//! An H.264/AVC (ITU-T H.264 | ISO/IEC 14496-10) video decoder in safe Rust,
//! with no dependencies.
//!
//! Section and table numbers in the source refer to ITU-T Rec. H.264.
//!
//! # Status
//!
//! Decodes progressive video of the Baseline, Main, High and High 10 profiles.
//! Everything else is reported as [`Error::Unsupported`]; see the README for
//! the plan.
//!
//! # Example
//!
//! ```no_run
//! use r264_tracer::{Decoder, nal};
//!
//! // For MP4 and MKV files, see the `container` module.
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
pub mod container;
mod deblock;
mod decoder;
mod dpb;
mod error;
mod frame;
mod inter;
mod intra;
mod job;
mod macroblock;
mod motion;
pub mod nal;
mod picture;
pub mod pps;
#[cfg(test)]
mod random_syntax;
mod sample;
mod scaling;
mod shared;
pub mod slice;
mod slice_context;
pub mod sps;
mod syntax;
mod transform;

pub use bits::BitReader;
pub use decoder::Decoder;
pub use error::{Error, Result};
pub use frame::Frame;
