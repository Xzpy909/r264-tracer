//! Decodes damaged and mixed-up versions of the streams in `tests/data`, to
//! find panics, pictures that take too long, and differences between decoding
//! with and without threads. Overflow is checked with
//!
//! ```sh
//! cargo test --profile fuzz --test fuzz -- --ignored --nocapture
//! ```
//!
//! `R264_ROUNDS` sets the number of streams and `R264_SEED` the first one's
//! seed. The seed of a stream that causes a panic is printed.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use std::{env, fs, panic, thread};

use r264_tracer::{Decoder, Frame, nal};

struct Random(u64);

impl Random {
    fn new(seed: u64) -> Random {
        Random(seed.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn below(&mut self, end: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as usize % end.max(1)
    }
}

/// Changes a few bytes, near the start more often than elsewhere.
fn damage_bytes(random: &mut Random, data: &mut Vec<u8>) {
    let end = match random.below(3) {
        0 => data.len().min(12),
        _ => data.len(),
    };
    let at = random.below(end);
    match random.below(6) {
        0 => data.truncate(at.max(1)),
        1 => {
            let count = random.below(40).min(data.len() - at);
            data.drain(at..at + count);
        }
        2 => data[at] = random.below(256) as u8,
        _ => data[at] ^= 1 << random.below(8),
    }
    if data.is_empty() {
        data.push(0);
    }
}

/// The NAL units of one or two streams with some of them damaged, lost,
/// repeated or in the wrong place.
fn damaged_units(random: &mut Random, streams: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut units = Vec::new();
    for _ in 0..1 + random.below(4) / 3 {
        let stream = &streams[random.below(streams.len())];
        units.extend(nal::annex_b_units(stream).map(<[u8]>::to_vec));
    }
    for _ in 0..1 + random.below(10) {
        let (a, b) = (random.below(units.len()), random.below(units.len()));
        match random.below(8) {
            0 if units.len() > 1 => {
                units.remove(a);
            }
            1 => units.insert(b, units[a].clone()),
            2 => units.swap(a, b),
            _ => damage_bytes(random, &mut units[a]),
        }
    }
    units
}

/// Decodes a stream and returns the frames, and how long the slowest NAL unit
/// took.
fn decode(units: &[Vec<u8>], threads: usize, alpha: bool) -> (Vec<Frame>, Duration) {
    let mut decoder = Decoder::with_threads(threads);
    // Only one of these can be on.
    decoder.decode_all_views(!alpha);
    decoder.decode_alpha(alpha);
    decoder.decode_all_layers(true);
    let mut frames = Vec::new();
    let mut slowest = Duration::ZERO;
    for unit in units {
        let start = Instant::now();
        let _ = decoder.decode_nal(unit);
        while let Some(frame) = decoder.next_frame() {
            frames.push(frame);
        }
        slowest = slowest.max(start.elapsed());
    }
    decoder.flush();
    frames.extend(std::iter::from_fn(|| decoder.next_frame()));
    (frames, slowest)
}

fn check(units: &[Vec<u8>], threads: usize, alpha: bool) -> Duration {
    let (frames, time) = decode(units, 0, alpha);
    assert!(decode(units, threads, alpha).0 == frames, "threads differ");
    time
}

#[test]
#[ignore = "takes long"]
fn damaged_streams() {
    let number = |name: &str, default: u64| {
        env::var(name).map_or(default, |value| value.parse().expect("a number"))
    };
    let first = number("R264_SEED", 0);
    let end = first + number("R264_ROUNDS", 40_000);
    let data = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data");
    let mut paths: Vec<_> = fs::read_dir(data)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "h264"))
        .collect();
    paths.sort();
    let streams: Vec<_> = paths.iter().map(|path| fs::read(path).unwrap()).collect();

    let next = AtomicU64::new(first);
    let work = || {
        let mut slowest = (Duration::ZERO, 0);
        let mut failed = Vec::new();
        loop {
            let seed = next.fetch_add(1, Ordering::Relaxed);
            if seed >= end {
                return (slowest, failed);
            }
            let units = damaged_units(&mut Random::new(seed), &streams);
            match panic::catch_unwind(|| check(&units, 1 + seed as usize % 4, seed / 4 % 2 == 1)) {
                Ok(time) => slowest = slowest.max((time, seed)),
                Err(_) => failed.push(seed),
            }
        }
    };
    let threads = thread::available_parallelism().map_or(1, |n| n.get());
    let results: Vec<_> = thread::scope(|scope| {
        let threads: Vec<_> = (0..threads).map(|_| scope.spawn(work)).collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    });
    let (time, seed) = results.iter().map(|(slowest, _)| *slowest).max().unwrap();
    println!("slowest NAL unit: {time:?}, with seed {seed}");
    let failed: Vec<_> = results.into_iter().flat_map(|(_, failed)| failed).collect();
    assert!(failed.is_empty(), "seeds that panic: {failed:?}");
}
