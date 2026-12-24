//! Measures how fast streams decode, without writing the frames anywhere.
//!
//! ```sh
//! cargo run --release --example bench -- clip.h264 other.h264
//! ```

use std::time::{Duration, Instant};

use r264_tracer::{Decoder, nal};

/// Each stream is decoded this often, and the fastest time counts.
const ROUNDS: u32 = 5;

fn decode(units: &[&[u8]]) -> (usize, Duration) {
    let start = Instant::now();
    let mut decoder = Decoder::new();
    let mut frames = 0;
    for unit in units {
        if let Err(error) = decoder.decode_nal(unit) {
            eprintln!("{error}");
        }
        while decoder.next_frame().is_some() {
            frames += 1;
        }
    }
    decoder.flush();
    while decoder.next_frame().is_some() {
        frames += 1;
    }
    (frames, start.elapsed())
}

fn main() {
    for path in std::env::args().skip(1) {
        let stream = match std::fs::read(&path) {
            Ok(stream) => stream,
            Err(error) => {
                eprintln!("{path}: {error}");
                continue;
            }
        };
        let units: Vec<_> = nal::annex_b_units(&stream).collect();
        let runs = (0..ROUNDS).map(|_| decode(&units));
        let (frames, time) = runs.min_by_key(|(_, time)| *time).unwrap_or_default();
        println!(
            "{path}: {frames} frames in {:.0} ms, {:.1} per second",
            time.as_secs_f64() * 1000.0,
            frames as f64 / time.as_secs_f64()
        );
    }
}
