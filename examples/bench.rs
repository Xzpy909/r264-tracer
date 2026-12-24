//! Measures how fast streams decode, without writing the frames anywhere.
//!
//! ```sh
//! cargo run --release --example bench -- clip.h264 other.h264
//! ```
//!
//! With `--threads 4` in front, four more threads decode.

use std::time::{Duration, Instant};

use r264_tracer::{Decoder, nal};

/// Each stream is decoded this often, and the fastest time counts.
const ROUNDS: u32 = 5;

fn decode(units: &[&[u8]], threads: usize) -> (usize, Duration) {
    let start = Instant::now();
    let mut decoder = Decoder::with_threads(threads);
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
    let mut args: Vec<_> = std::env::args().skip(1).collect();
    let mut threads = 0;
    if args.len() > 1 && args[0] == "--threads" {
        threads = args[1].parse().expect("a number of threads");
        args.drain(..2);
    }
    for path in args {
        let stream = match std::fs::read(&path) {
            Ok(stream) => stream,
            Err(error) => {
                eprintln!("{path}: {error}");
                continue;
            }
        };
        let units: Vec<_> = nal::annex_b_units(&stream).collect();
        let runs = (0..ROUNDS).map(|_| decode(&units, threads));
        let (frames, time) = runs.min_by_key(|(_, time)| *time).unwrap_or_default();
        println!(
            "{path}: {frames} frames in {:.0} ms, {:.1} per second",
            time.as_secs_f64() * 1000.0,
            frames as f64 / time.as_secs_f64()
        );
    }
}
