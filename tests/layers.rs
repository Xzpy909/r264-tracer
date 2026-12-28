//! Decodes all layers of scalable video, whole and damaged.

mod common;

use r264_tracer::nal::{self, NalType, NalUnit};
use r264_tracer::{Decoder, Frame};

macro_rules! stream {
    ($name:literal) => {
        (
            $name,
            include_bytes!(concat!("data/", $name, ".h264")).as_slice(),
            include_str!(concat!("data/", $name, ".crc32")),
        )
    };
}

/// With the checksums of the highest layer.
const STREAMS: [(&str, &[u8], &str); 4] = [
    // Two more parts of the coefficients for a better quality.
    stream!("layers-quality"),
    // Three sizes, each covering only a part of the next one. For the second one,
    // that part changes from frame to frame.
    stream!("layers-windows"),
    // Twice the size, in pairs of fields.
    stream!("layers-fields"),
    // Pairs of field or frame macroblocks over progressive video.
    stream!("layers-pairs"),
];

/// Decodes whatever can be decoded. Returns the frames and the error count.
fn decode(units: &[&[u8]], threads: usize) -> (Vec<Frame>, usize) {
    let mut decoder = Decoder::with_threads(threads);
    decoder.decode_all_layers(true);
    let is_error = |unit: &&&[u8]| decoder.decode_nal(unit).is_err();
    let errors = units.iter().filter(is_error).count();
    decoder.flush();
    let frames = std::iter::from_fn(|| decoder.next_frame()).collect();
    (frames, errors)
}

fn is_lowest(unit: &[u8]) -> bool {
    matches!(unit[0] & 0x1f, 1 | 5)
}

fn is_slice(unit: &[u8]) -> bool {
    let is_higher = |unit: NalUnit| unit.kind == NalType::LayerSlice;
    is_lowest(unit) || NalUnit::parse(unit).is_ok_and(is_higher)
}

#[test]
fn all_layers_match_the_reference() {
    for (name, stream, checksums) in STREAMS {
        let units: Vec<_> = nal::annex_b_units(stream).collect();
        let (frames, errors) = decode(&units, 0);
        assert_eq!(errors, 0, "{name}");
        assert!(frames.iter().all(|frame| !frame.is_damaged()), "{name}");
        let checksum = |frame: &Frame| format!("{:08x}", common::crc32(&common::raw(frame)));
        let actual: Vec<_> = frames.iter().map(checksum).collect();
        let expected: Vec<_> = checksums.lines().collect();
        assert_eq!(actual, expected, "{name}");

        // Without asking for more there is only the lowest layer, just as if the
        // others were not in the stream.
        let lowest = common::decode(stream);
        assert_eq!(lowest.len(), frames.len(), "{name}");
        let units: Vec<_> = units
            .into_iter()
            .filter(|unit| is_lowest(unit) || matches!(unit[0] & 0x1f, 7 | 8))
            .collect();
        let (alone, errors) = decode(&units, 0);
        assert_eq!(errors, 0, "{name}");
        assert_eq!(alone.len(), frames.len(), "{name}");
        for ((lowest, alone), frame) in lowest.iter().zip(&alone).zip(&frames) {
            assert!(common::raw(lowest) == common::raw(alone), "{name}");
            assert!(common::raw(lowest) != common::raw(frame), "{name}");
        }
    }
}

#[test]
fn threads_change_nothing() {
    for (name, stream, _) in STREAMS {
        let units: Vec<_> = nal::annex_b_units(stream).collect();
        for step in [usize::MAX, 3, 4, 5, 7] {
            // Whole, and with some slices missing.
            let is_kept = |&(i, unit): &(usize, &&[u8])| i % step != 2 || !is_slice(unit);
            let kept: Vec<_> = units.iter().enumerate().filter(is_kept).collect();
            let units: Vec<_> = kept.into_iter().map(|(_, &unit)| unit).collect();
            let (expected, _) = decode(&units, 0);
            for threads in [1, 2, 5] {
                let (frames, _) = decode(&units, threads);
                assert!(frames == expected, "{name}, {step}, {threads} threads");
            }
        }
    }
}

/// Each slice of the lowest layer is lost once, and decoding starts at each of
/// them. Frames that are not called damaged have to be right.
#[test]
fn lost_slices() {
    for (name, stream, _) in STREAMS {
        let units: Vec<_> = nal::annex_b_units(stream).collect();
        let (expected, _) = decode(&units, 0);
        let expected: Vec<_> = expected.iter().map(common::raw).collect();
        for lost in (0..units.len()).filter(|&i| is_lowest(units[i])) {
            for is_start in [false, true] {
                let is_kept = |&(i, unit): &(usize, &&[u8])| match is_start {
                    true => i >= lost || !is_slice(unit),
                    false => i != lost,
                };
                let kept = units.iter().enumerate().filter(is_kept);
                let kept: Vec<_> = kept.map(|(_, &unit)| unit).collect();
                let (frames, _) = decode(&kept, 0);
                let mut right = frames.iter().filter(|frame| !frame.is_damaged());
                assert!(
                    right.all(|frame| expected.contains(&common::raw(frame))),
                    "{name}, unit {lost}, start {is_start}"
                );
                if !is_start {
                    assert!(frames.iter().any(Frame::is_damaged), "{name}, unit {lost}");
                }
            }
        }
    }
}

/// Damaged macroblocks of a higher layer come from the lower one.
#[test]
fn damaged_higher_layers() {
    for (name, stream, _) in STREAMS {
        let units: Vec<_> = nal::annex_b_units(stream).collect();
        let (expected, _) = decode(&units, 0);
        let is_higher = |&i: &usize| is_slice(units[i]) && !is_lowest(units[i]);
        for damaged in (0..units.len()).filter(is_higher) {
            if units[damaged].len() < 40 {
                continue;
            }
            let mut units = units.clone();
            units[damaged] = &units[damaged][..units[damaged].len() / 2];
            let (frames, _) = decode(&units, 0);
            assert_eq!(frames.len(), expected.len(), "{name}, unit {damaged}");
            for (frame, expected) in frames.iter().zip(&expected) {
                let is_right = common::raw(frame) == common::raw(expected);
                assert!(is_right || frame.is_damaged(), "{name}, unit {damaged}");
            }
            assert!(
                frames.iter().any(Frame::is_damaged),
                "{name}, unit {damaged}"
            );
        }
    }
}
