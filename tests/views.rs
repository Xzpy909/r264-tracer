//! Decodes all views of 3D video, whole and damaged.

mod common;

use r264_tracer::nal::{self, NalType, NalUnit};
use r264_tracer::{ChromaFormat, Decoder, Frame};

macro_rules! stream {
    ($name:literal) => {
        (
            $name,
            include_bytes!(concat!("data/", $name, ".h264")).as_slice(),
            include_str!(concat!("data/", $name, ".crc32")),
        )
    };
}

/// Each with two views, and the checksums of both on one line for each frame.
const STREAMS: [(&str, &[u8], &str); 5] = [
    // B slices that are references too, and commands for reference lists.
    stream!("views"),
    // Pairs of fields, with implicit weights and temporal direct prediction.
    stream!("views-fields"),
    // Pairs of field or frame macroblocks.
    stream!("views-pairs"),
    // Colour planes that are coded separately, with several slices each.
    stream!("views-planes"),
    // The slices of the planes are mixed.
    stream!("views-planes-fields"),
];

/// Decodes whatever can be decoded. Returns the frames and the error count.
fn decode(units: &[&[u8]], threads: usize) -> (Vec<Frame>, usize) {
    let mut decoder = Decoder::with_threads(threads);
    decoder.decode_all_views(true);
    let is_error = |unit: &&&[u8]| decoder.decode_nal(unit).is_err();
    let errors = units.iter().filter(is_error).count();
    decoder.flush();
    let frames = std::iter::from_fn(|| decoder.next_frame()).collect();
    (frames, errors)
}

fn is_other_view(unit: &[u8]) -> bool {
    NalUnit::parse(unit).is_ok_and(|unit| unit.kind == NalType::ViewSlice)
}

fn is_first_view(unit: &[u8]) -> bool {
    matches!(unit[0] & 0x1f, 1 | 5)
}

/// The samples of the first view and of the other one.
fn raw(frame: &Frame) -> [Vec<u8>; 2] {
    [frame, &frame.views()[0]].map(common::raw)
}

#[test]
fn all_views_match_the_reference() {
    for (name, stream, checksums) in STREAMS {
        let units: Vec<_> = nal::annex_b_units(stream).collect();
        let (frames, errors) = decode(&units, 0);
        assert_eq!(errors, 0, "{name}");
        let checksum = |frame: &Frame| format!("{:08x}", common::crc32(&common::raw(frame)));
        let line = |frame: &Frame| {
            let [other] = frame.views() else {
                panic!("{name}: {} other views", frame.views().len());
            };
            assert_eq!((frame.view_id(), other.view_id()), (0, 1), "{name}");
            assert!(!frame.is_damaged() && !other.is_damaged(), "{name}");
            format!("{} {}", checksum(frame), checksum(other))
        };
        let actual: Vec<_> = frames.iter().map(line).collect();
        let expected: Vec<_> = checksums.lines().collect();
        assert_eq!(actual, expected, "{name}");

        // Without asking for more there is only the first view.
        let first = common::decode(stream);
        assert_eq!(first.len(), frames.len(), "{name}");
        for (alone, frame) in first.iter().zip(&frames) {
            assert!(alone.views().is_empty(), "{name}");
            assert!(common::raw(alone) == common::raw(frame), "{name}");
        }
    }
}

#[test]
fn threads_change_nothing() {
    for (name, stream, _) in STREAMS {
        let units: Vec<_> = nal::annex_b_units(stream).collect();
        for step in [usize::MAX, 3, 4, 5, 7] {
            // Whole, and with some slices missing.
            let is_slice = |unit: &[u8]| is_first_view(unit) || is_other_view(unit);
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

/// Each picture of each view is lost once. Frames that are not called damaged
/// have to be right.
#[test]
fn lost_pictures() {
    for (name, stream, _) in STREAMS {
        let units: Vec<_> = nal::annex_b_units(stream).collect();
        let (expected, _) = decode(&units, 0);
        for lost in 0..units.len() {
            let is_other = is_other_view(units[lost]);
            if !is_other && !is_first_view(units[lost]) {
                continue;
            }
            let mut units = units.clone();
            units.remove(lost);
            let (frames, _) = decode(&units, 0);
            let case = format!("{name} without unit {lost}");
            let mut damaged = 0;
            for frame in &frames {
                for frame in std::iter::once(frame).chain(frame.views()) {
                    if frame.is_damaged() {
                        damaged += 1;
                        continue;
                    }
                    let samples = common::raw(frame);
                    let is_same = |other: &Frame| {
                        other.view_id() == frame.view_id() && common::raw(other) == samples
                    };
                    let mut all = expected.iter().flat_map(|f| f.views().iter().chain([f]));
                    assert!(all.any(is_same), "{case}");
                }
            }
            if is_other {
                // The first view needs nothing from the others.
                assert_eq!(frames.len(), expected.len(), "{case}");
                for (frame, expected) in frames.iter().zip(&expected) {
                    assert!(!frame.is_damaged(), "{case}");
                    assert!(common::raw(frame) == common::raw(expected), "{case}");
                }
            }
            println!("{case}: {} frames, {damaged} damaged", frames.len());
        }
    }
}

/// The stream says that there is a third view between the two, but it never comes.
#[test]
fn a_view_that_never_comes() {
    let (_, stream, _) = STREAMS[0];
    let units: Vec<_> = nal::annex_b_units(stream).collect();
    let (expected, _) = decode(&units, 0);
    let views_0_5_1 = [
        0x6f, 0x80, 0x00, 0x15, 0xac, 0xe4, 0x18, 0x99, 0x73, 0x2d, 0x57, 0x55, 0x8a, 0xc7, 0x20,
    ];
    let replace = |unit: &&'static [u8]| match unit[0] & 0x1f {
        15 => views_0_5_1.to_vec(),
        _ => unit.to_vec(),
    };
    let units: Vec<_> = units.iter().map(replace).collect();
    let units: Vec<_> = units.iter().map(|unit| &unit[..]).collect();
    let (frames, errors) = decode(&units, 0);
    assert_eq!(errors, 0);
    assert!(frames == expected);
}

#[test]
fn separate_planes_of_views() {
    let (_, stream, _) = STREAMS[3];
    let units: Vec<_> = nal::annex_b_units(stream).collect();
    for frame in decode(&units, 0).0 {
        assert_eq!(frame.views().len(), 1);
        assert!(frame.views()[0].views().is_empty());
        for view in [&frame, &frame.views()[0]] {
            assert_eq!(view.chroma_format(), ChromaFormat::Yuv444);
            assert_eq!(view.plane_size(2), (96, 64));
        }
    }
}

#[test]
fn other_views_can_be_left_out_later() {
    // A change between the slices of a picture would split it, so only those with one.
    for (name, stream, _) in &STREAMS[..3] {
        let expected = common::decode(stream);
        let units: Vec<_> = nal::annex_b_units(stream).collect();
        for change in 0..units.len() {
            let mut decoder = Decoder::new();
            decoder.decode_all_views(true);
            for (i, unit) in units.iter().enumerate() {
                if i == change {
                    decoder.decode_all_views(false);
                }
                decoder.decode_nal(unit).unwrap();
            }
            decoder.flush();
            let frames: Vec<_> = std::iter::from_fn(|| decoder.next_frame()).collect();
            assert_eq!(frames.len(), expected.len(), "{name}, {change}");
            for (frame, expected) in frames.iter().zip(&expected) {
                assert!(
                    common::raw(frame) == common::raw(expected),
                    "{name}, {change}"
                );
            }
        }
    }
}

/// Decodes a stream the way an MP4 file stores it, with a second box for the
/// parameter sets of the other view.
#[test]
fn samples_from_files() {
    let (_, stream, _) = STREAMS[0];
    let units: Vec<_> = nal::annex_b_units(stream).collect();
    let (expected, _) = decode(&units, 0);
    let config = |sps: u8| {
        let mut config = vec![1, 0, 0, 0, 0xff];
        for (kind, count) in [(sps, 0xe0), (8, 0)] {
            let sets: Vec<_> = units.iter().filter(|u| u[0] & 0x1f == kind).collect();
            config.push(count | sets.len() as u8);
            for set in sets {
                config.extend((set.len() as u16).to_be_bytes());
                config.extend_from_slice(set);
            }
        }
        config
    };
    let mut decoder = Decoder::new();
    decoder.decode_all_views(true);
    decoder.configure(&config(7)).unwrap();
    decoder.configure(&config(15)).unwrap();
    let mut sample = Vec::new();
    let mut time = 0;
    let mut frames = Vec::new();
    for unit in units
        .iter()
        .filter(|u| matches!(u[0] & 0x1f, 1 | 5 | 14 | 20))
    {
        sample.extend((unit.len() as u32).to_be_bytes());
        sample.extend_from_slice(unit);
        if is_other_view(unit) {
            decoder.decode_sample(&sample, Some(time)).unwrap();
            frames.extend(std::iter::from_fn(|| decoder.next_frame()));
            sample.clear();
            time += 1;
        }
    }
    decoder.flush();
    frames.extend(std::iter::from_fn(|| decoder.next_frame()));
    assert_eq!(frames.len(), expected.len());
    for (frame, expected) in frames.iter().zip(&expected) {
        assert!(raw(frame) == raw(expected));
        assert!(frame.timestamp().is_some());
        assert_eq!(frame.views()[0].timestamp(), frame.timestamp());
    }
}
