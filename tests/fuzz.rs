//! Decodes damaged and mixed-up versions of the streams in `tests/data`, to
//! find panics, pictures that take too long, and differences between decoding
//! with and without threads. Another test does it with the MP4 and MKV files.
//! Overflow is checked with
//!
//! ```sh
//! cargo test --profile fuzz --test fuzz -- --ignored --nocapture
//! ```
//!
//! `R264_ROUNDS` sets the number of streams and `R264_SEED` the first one's
//! seed. The seed of a stream that causes a panic is printed.

use std::io::Cursor;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use std::{env, fs, panic, thread};

use r264_tracer::container::VideoFile;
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

/// Decodes a stream and returns the frames, and how long the slowest step
/// took.
fn decode(units: &[Vec<u8>], threads: usize) -> (Vec<Frame>, Duration) {
    let mut decoder = Decoder::with_threads(threads);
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

fn check(units: &[Vec<u8>], threads: usize) -> Duration {
    let (frames, time) = decode(units, 0);
    assert!(decode(units, threads).0 == frames, "threads differ");
    time
}

/// Reads a damaged file to the end, seeks and reads it again. Returns how long
/// the slowest step took.
fn read_file(random: &mut Random, files: &[Vec<u8>]) -> Duration {
    let mut data = files[random.below(files.len())].clone();
    for _ in 0..1 + random.below(6) {
        damage_bytes(random, &mut data);
    }
    // No step can be repeated more often than there are bytes.
    let limit = data.len();
    let start = Instant::now();
    let Ok(mut file) = VideoFile::open(Cursor::new(data)) else {
        return start.elapsed();
    };
    let mut slowest = start.elapsed();
    let mut decoder = Decoder::new();
    for _ in 0..3 {
        let mut steps = 0;
        loop {
            let start = Instant::now();
            match file.next_packet() {
                Ok(Some(packet)) => drop(decoder.decode_packet(&packet)),
                Ok(None) => break,
                Err(_) => {}
            }
            while decoder.next_frame().is_some() {}
            slowest = slowest.max(start.elapsed());
            steps += 1;
            assert!(steps <= limit, "no end");
        }
        let start = Instant::now();
        decoder.reset();
        let _ = file.seek(Duration::from_millis(random.below(4000) as u64));
        slowest = slowest.max(start.elapsed());
    }
    slowest
}

/// The files in `tests/data` with one of these extensions.
fn test_files(extensions: &[&str]) -> Vec<Vec<u8>> {
    let data = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data");
    let mut paths: Vec<_> = fs::read_dir(data)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            let extension = path.extension().and_then(|e| e.to_str());
            extension.is_some_and(|e| extensions.contains(&e))
        })
        .collect();
    paths.sort();
    paths.iter().map(|path| fs::read(path).unwrap()).collect()
}

#[test]
#[ignore = "takes long"]
fn damaged_streams() {
    let streams = test_files(&["h264"]);
    run(40_000, |seed| {
        let units = damaged_units(&mut Random::new(seed), &streams);
        check(&units, 1 + seed as usize % 4)
    });
}

#[test]
#[ignore = "takes long"]
fn damaged_files() {
    let files = test_files(&["mp4", "mkv"]);
    run(200_000, |seed| read_file(&mut Random::new(seed), &files));
}

/// Calls `test` with many seeds. It returns how long its slowest step took.
fn run(rounds: u64, test: impl Fn(u64) -> Duration + Sync + panic::RefUnwindSafe) {
    let number = |name: &str, default: u64| {
        env::var(name).map_or(default, |value| value.parse().expect("a number"))
    };
    let first = number("R264_SEED", 0);
    let end = first + number("R264_ROUNDS", rounds);

    let next = AtomicU64::new(first);
    let work = || {
        let mut slowest = (Duration::ZERO, 0);
        let mut failed = Vec::new();
        loop {
            let seed = next.fetch_add(1, Ordering::Relaxed);
            if seed >= end {
                return (slowest, failed);
            }
            match panic::catch_unwind(|| test(seed)) {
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
    println!("slowest step: {time:?}, with seed {seed}");
    let failed: Vec<_> = results.into_iter().flat_map(|(_, failed)| failed).collect();
    assert!(failed.is_empty(), "seeds that panic: {failed:?}");
}
