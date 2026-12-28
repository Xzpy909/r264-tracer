//! Decodes the streams in `tests/data` and damaged versions of them.

mod common;

use r264_tracer::nal::{self, NalType, NalUnit};
use r264_tracer::{ChromaFormat, ColourDescription, Decoder, Frame, Scan};
use r264_tracer::{pps::Pps, slice::SliceHeader, sps::Sps};

macro_rules! stream {
    ($name:literal) => {
        (
            $name,
            include_bytes!(concat!("data/", $name, ".h264")).as_slice(),
            include_str!(concat!("data/", $name, ".crc32")),
        )
    };
}

const STREAMS: [(&str, &[u8], &str); 43] = [
    stream!("slices"),
    stream!("sliced-deblocking"),
    stream!("noise"),
    stream!("inter"),
    // Picture order count types 0 and 1.
    stream!("random-reordered"),
    stream!("random-gaps"),
    // Intra pictures only.
    stream!("random"),
    // CABAC and B slices, with temporal direct prediction.
    stream!("main"),
    stream!("main-cavlc"),
    stream!("random-main"),
    stream!("random-main-2"),
    // The 8x8 transform and scaling matrices.
    stream!("high"),
    stream!("high-cavlc"),
    stream!("random-high"),
    // 10 bits per sample.
    stream!("high10"),
    stream!("random-high10"),
    // No chroma.
    stream!("random-grey"),
    // Frames and pairs of fields.
    stream!("random-fields"),
    stream!("random-fields-high10"),
    // Pairs of field or frame macroblocks.
    stream!("interlaced"),
    stream!("interlaced-cavlc"),
    stream!("random-pairs"),
    stream!("random-pairs-high10"),
    // Slice groups, slices in any order and redundant slices.
    stream!("random-groups"),
    // 4:2:2 chroma.
    stream!("high10-422"),
    stream!("interlaced-422"),
    stream!("random-422"),
    stream!("random-pairs-high10-422"),
    // Lossless macroblocks.
    stream!("lossless"),
    stream!("lossless-high10-422"),
    stream!("random-lossless"),
    stream!("random-pairs-lossless-high10-422"),
    // 4:4:4 chroma, and RGB.
    stream!("high10-444"),
    stream!("interlaced-444"),
    stream!("rgb"),
    stream!("lossless-rgb"),
    stream!("random-high10-444"),
    stream!("random-pairs-lossless-444"),
    // 12 and 14 bits per sample.
    stream!("random-fields-high14"),
    stream!("random-pairs-high12-422"),
    stream!("random-pairs-high14-444"),
    // Without key frames after the first.
    stream!("refresh"),
    // With a description of its colours.
    stream!("display"),
];

fn crc32(data: &[u8]) -> u32 {
    !data.iter().fold(!0, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte), |crc, _| {
            (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg())
        })
    })
}

/// Decodes whatever can be decoded. Returns the frames and the error count.
fn decode_damaged<'a>(units: impl IntoIterator<Item = &'a [u8]>) -> (Vec<Frame>, usize) {
    let mut decoder = Decoder::new();
    let errors = units
        .into_iter()
        .filter(|unit| decoder.decode_nal(unit).is_err())
        .count();
    decoder.flush();
    (
        std::iter::from_fn(|| decoder.next_frame()).collect(),
        errors,
    )
}

fn luma(frame: &Frame) -> impl Iterator<Item = &[u8]> {
    frame.rows(0).expect("8 bits")
}

fn is_slice(unit: &[u8]) -> bool {
    matches!(unit[0] & 0x1f, 1 | 5)
}

#[test]
fn frames_match_the_reference() {
    for (name, stream, checksums) in STREAMS {
        let frames = common::decode(stream);
        let actual: Vec<_> = frames
            .iter()
            .map(|f| format!("{:08x}", crc32(&common::raw(f))))
            .collect();
        let expected: Vec<_> = checksums.lines().collect();
        assert_eq!(actual, expected, "{name}");
    }
}

#[test]
fn frames_with_more_bits() {
    let (_, stream, _) = STREAMS.into_iter().find(|s| s.0 == "high10").unwrap();
    let frame = &common::decode(stream)[0];
    assert_eq!([0, 1, 2].map(|plane| frame.bit_depth(plane)), [10; 3]);
    assert!(frame.rows(0).is_none());
    let samples = frame.to_i420_16();
    let rows = (0..3).flat_map(|plane| frame.rows_16(plane).unwrap().flatten());
    assert!(rows.eq(&samples));
    let rounded = samples.iter().map(|&s| ((s + 2) / 4).min(255) as u8);
    assert!(rounded.eq(frame.to_i420()));

    let (_, stream, _) = STREAMS[0];
    let frame = &common::decode(stream)[0];
    assert_eq!(frame.bit_depth(0), 8);
    assert!(frame.rows_16(0).is_none());
    let bytes = frame.to_i420().into_iter().map(u16::from);
    assert!(bytes.eq(frame.to_i420_16()));
}

#[test]
fn frames_with_more_chroma() {
    let (_, stream, _) = STREAMS[0];
    let frame = &common::decode(stream)[0];
    assert_eq!(frame.chroma_format(), ChromaFormat::Yuv420);

    let (_, stream, _) = STREAMS.into_iter().find(|s| s.0 == "high10-422").unwrap();
    let frame = &common::decode(stream)[0];
    assert_eq!(frame.chroma_format(), ChromaFormat::Yuv422);
    // An odd number of rows is only possible here.
    let sizes = [0, 1, 2].map(|plane| frame.plane_size(plane));
    assert_eq!(sizes, [(150, 87), (75, 87), (75, 87)]);

    // Every two rows of chroma become one, and the last one stays alone.
    let mut expected: Vec<u16> = frame.rows_16(0).unwrap().flatten().copied().collect();
    for plane in 1..3 {
        let rows: Vec<_> = frame.rows_16(plane).unwrap().collect();
        for pair in rows.chunks(2) {
            let both = pair[0].iter().zip(pair[pair.len() - 1]);
            expected.extend(both.map(|(a, b)| (a + b).div_ceil(2)));
        }
    }
    assert_eq!(frame.to_i420_16(), expected);
    let rounded = expected.iter().map(|&s| ((s + 2) / 4).min(255) as u8);
    assert!(rounded.eq(frame.to_i420()));

    let (_, stream, _) = STREAMS.into_iter().find(|s| s.0 == "high10-444").unwrap();
    let frame = &common::decode(stream)[0];
    assert_eq!(frame.chroma_format(), ChromaFormat::Yuv444);
    assert!(!frame.is_rgb());
    // Here an odd number of columns is possible too.
    let sizes = [0, 1, 2].map(|plane| frame.plane_size(plane));
    assert_eq!(sizes, [(149, 87); 3]);

    // Every four samples of chroma become one.
    let mut expected: Vec<u16> = frame.rows_16(0).unwrap().flatten().copied().collect();
    for plane in 1..3 {
        let rows: Vec<_> = frame.rows_16(plane).unwrap().collect();
        for y in (0..87).step_by(2) {
            for x in (0..149).step_by(2) {
                let (right, below) = ((x + 1).min(148), (y + 1).min(86));
                let sum = rows[y][x] + rows[y][right] + rows[below][x] + rows[below][right];
                expected.push((sum + 2) / 4);
            }
        }
    }
    assert_eq!(frame.to_i420_16(), expected);
    assert_eq!(frame.to_i420().len(), expected.len());
}

#[test]
fn frames_with_rgb() {
    for name in ["rgb", "lossless-rgb"] {
        let (_, stream, _) = STREAMS.into_iter().find(|s| s.0 == name).unwrap();
        let frame = &common::decode(stream)[0];
        assert_eq!(frame.chroma_format(), ChromaFormat::Yuv444);
        assert!(frame.is_rgb());
    }
}

#[test]
fn messages_come_with_their_frame() {
    // With frames in another order, and with two fields for each frame.
    for name in ["main", "random-fields"] {
        let (_, stream, _) = STREAMS.into_iter().find(|s| s.0 == name).unwrap();
        let captions = |number: u8| [[0xfc, number, 0], [0, 0, 3], [0xff, 0, number]];
        for threads in [0, 2] {
            let mut decoder = Decoder::with_threads(threads);
            let mut number = 0;
            for unit in nal::annex_b_units(stream) {
                // The first slice of a picture starts with macroblock 0.
                if is_slice(unit) && unit[1] & 0x80 != 0 {
                    number += 1;
                    decoder
                        .decode_nal(&common::message(200, &[number; 3]))
                        .unwrap();
                    let unit = common::captions(&captions(number));
                    decoder.decode_nal(&unit).unwrap();
                    decoder.set_timestamp(Some(number.into()));
                }
                decoder.decode_nal(unit).unwrap();
            }
            decoder.flush();
            let mut seen = 0;
            while let Some(frame) = decoder.next_frame() {
                let first = frame.timestamp().unwrap() as u8;
                let count = frame.sei_messages().len() as u8 / 2;
                assert!(count == 1 || (count == 2 && name == "random-fields"));
                let numbers = first..first + count;
                let kept = frame.sei_messages().iter().filter(|m| m.kind == 200);
                let kept: Vec<_> = kept.map(|message| message.payload.clone()).collect();
                let expected: Vec<_> = numbers.clone().map(|n| vec![n; 3]).collect();
                assert_eq!(kept, expected, "{name}");
                let expected: Vec<_> = numbers.flat_map(captions).collect();
                assert_eq!(frame.captions(), expected, "{name}");
                seen += count;
            }
            assert_eq!(seen, number, "{name}");
        }
    }
}

#[test]
fn starts_without_a_key_frame() {
    let (_, stream, _) = STREAMS.into_iter().find(|s| s.0 == "refresh").unwrap();
    let recovery_points = common::check_starts(stream, "refresh");
    assert_eq!(recovery_points, 3);
}

#[test]
fn frames_tell_how_to_show_them() {
    let find = |name| STREAMS.into_iter().find(|s| s.0 == name).unwrap().1;
    let frame = &common::decode(find("display"))[0];
    assert_eq!(frame.sample_aspect_ratio(), Some((40, 33)));
    let colours = ColourDescription {
        colour_primaries: 9,
        transfer_characteristics: 16,
        matrix_coefficients: 9,
    };
    assert_eq!(frame.colour_description(), Some(colours));
    assert!(frame.is_full_range());
    assert_eq!(frame.scan(), Scan::Progressive);

    let frame = &common::decode(find("interlaced"))[0];
    assert_eq!(frame.sample_aspect_ratio(), Some((1, 1)));
    assert_eq!(frame.colour_description(), None);
    assert!(!frame.is_full_range());
    let has = |name, scan| {
        let frames = common::decode(find(name));
        frames.iter().filter(|f| f.scan() == scan).count()
    };
    assert_eq!(has("interlaced", Scan::TopFieldFirst), 8);
    assert_eq!(has("random-fields", Scan::TopFieldFirst), 8);
    assert_eq!(has("random-fields", Scan::BottomFieldFirst), 6);
    assert_eq!(has("random-fields", Scan::Progressive), 10);

    // A picture timing message says that each second picture is a whole frame.
    let mut decoder = Decoder::new();
    let mut pictures = 0;
    for unit in nal::annex_b_units(find("interlaced")) {
        // The first bit after the header is 1 in the first slice of a picture.
        if is_slice(unit) && unit[1] & 0x80 != 0 {
            pictures += 1;
            if pictures % 2 == 0 {
                decoder.decode_nal(&[6, 1, 1, 0x04, 0x80]).unwrap();
            }
        }
        decoder.decode_nal(unit).unwrap();
    }
    decoder.flush();
    let frames: Vec<_> = std::iter::from_fn(|| decoder.next_frame()).collect();
    let progressive = frames.iter().filter(|f| f.scan() == Scan::Progressive);
    assert_eq!((progressive.count(), frames.len()), (4, 8));
}

/// Decodes as an application does, which takes frames as they come.
fn decode_with_threads<'a>(
    units: impl IntoIterator<Item = &'a [u8]>,
    threads: usize,
) -> Vec<Frame> {
    let mut decoder = Decoder::with_threads(threads);
    let mut frames = Vec::new();
    for unit in units {
        let _ = decoder.decode_nal(unit);
        frames.extend(std::iter::from_fn(|| decoder.next_frame()));
    }
    decoder.flush();
    frames.extend(std::iter::from_fn(|| decoder.next_frame()));
    frames
}

#[test]
fn threads_change_nothing() {
    for (name, stream, _) in STREAMS {
        let units: Vec<_> = nal::annex_b_units(stream).collect();
        // Whole, and with every fifth slice missing.
        let is_kept = |i: usize| i % 5 != 3 || !is_slice(units[i]);
        let damaged: Vec<_> = (0..units.len())
            .filter(|&i| is_kept(i))
            .map(|i| units[i])
            .collect();
        for units in [units, damaged] {
            let (expected, _) = decode_damaged(units.iter().copied());
            for threads in [1, 2, 5] {
                let frames = decode_with_threads(units.iter().copied(), threads);
                assert!(frames == expected, "{name} with {threads} threads");
            }
        }
    }
}

#[test]
fn a_decoder_with_threads_can_go_away_early() {
    let (_, stream, _) = STREAMS[3];
    let mut decoder = Decoder::with_threads(2);
    for unit in nal::annex_b_units(stream) {
        decoder.decode_nal(unit).unwrap();
    }
}

/// Decodes a stream the way it would be stored in an MP4 or MKV file, with
/// timestamps in display order, and starts again in the middle of it.
#[test]
fn samples_from_files() {
    let (_, stream, _) = STREAMS.into_iter().find(|s| s.0 == "inter").unwrap();
    let expected = common::decode(stream);
    let mut config = vec![1, 0, 0, 0, 0xff];
    let mut samples: Vec<Vec<u8>> = Vec::new();
    for kind in [7, 8] {
        let is_wanted = |unit: &&[u8]| unit[0] & 0x1f == kind;
        let unit = nal::annex_b_units(stream).find(is_wanted).unwrap();
        config.push(1);
        config.extend((unit.len() as u16).to_be_bytes());
        config.extend(unit);
    }
    for unit in nal::annex_b_units(stream).filter(|unit| is_slice(unit)) {
        if starts_picture(unit) {
            samples.push(Vec::new());
        }
        let sample = samples.last_mut().unwrap();
        sample.extend((unit.len() as u32).to_be_bytes());
        sample.extend(unit);
    }
    let is_key = |sample: &[u8]| sample[4] & 0x1f == 5;
    assert!(is_key(&samples[6]));

    for threads in [0, 3] {
        let mut decoder = Decoder::with_threads(threads);
        decoder.configure(&config).unwrap();
        // The decoding order is the display order here.
        for (time, sample) in samples.iter().enumerate().take(4) {
            decoder.decode_sample(sample, Some(time as i64)).unwrap();
        }
        for first in [6, 0] {
            decoder.reset();
            for (time, sample) in samples.iter().enumerate().skip(first) {
                decoder.decode_sample(sample, Some(time as i64)).unwrap();
            }
            decoder.flush();
            let frames: Vec<_> = std::iter::from_fn(|| decoder.next_frame()).collect();
            let times = frames.iter().map(|frame| frame.timestamp().unwrap());
            assert!(times.eq(first as i64..expected.len() as i64));
            for (frame, expected) in frames.iter().zip(&expected[first..]) {
                assert!(common::raw(frame) == common::raw(expected));
            }
        }
    }
}

#[test]
fn slices_can_come_in_any_order() {
    for (name, stream, _) in STREAMS {
        let mut units: Vec<_> = nal::annex_b_units(stream).collect();
        for picture in units.chunk_by_mut(|a, b| is_slice(a) && is_slice(b) && !starts_picture(b)) {
            picture.reverse();
        }
        let (frames, errors) = decode_damaged(units);
        assert_eq!(errors, 0, "{name}");
        assert!(frames == common::decode(stream), "{name}");
    }
}

/// Whether `first_mb_in_slice` is 0, which is a single one bit.
fn starts_picture(slice: &[u8]) -> bool {
    slice[1] & 0x80 != 0
}

#[test]
fn a_lost_slice_leaves_the_rest_intact() {
    let (_, stream, _) = STREAMS[0];
    let units: Vec<_> = nal::annex_b_units(stream).collect();
    let lost = units
        .iter()
        .position(|u| is_slice(u) && !starts_picture(u))
        .unwrap();
    let kept = units
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != lost)
        .map(|(_, u)| *u);
    let (frames, errors) = decode_damaged(kept);
    let intact = common::decode(stream);
    assert_eq!(errors, 0);
    assert_eq!(frames.len(), intact.len());
    assert!(frames[0].missing_macroblocks() > 0);
    // The rows of the first slice are far enough from the missing one.
    assert!(luma(&frames[0]).take(8).eq(luma(&intact[0]).take(8)));
    assert!(frames[1..] == intact[1..]);
}

/// Mean difference between the luma samples of two frames.
fn difference(a: &Frame, b: &Frame) -> f64 {
    let pairs = luma(a).flatten().zip(luma(b).flatten());
    let sum: u64 = pairs.map(|(a, b)| u64::from(a.abs_diff(*b))).sum();
    sum as f64 / (a.width() * a.height()) as f64
}

#[test]
fn lost_slices_are_concealed() {
    // The slice to lose, and the largest difference in its frame.
    for (stream, lost, limit) in [
        // From another frame. Grey areas would be 21 and 20.
        ("inter", 3, 3.0),
        ("main", 5, 7.0),
        // From around the slice, in the first picture. Grey would be 11.
        ("slices", 1, 6.0),
        ("interlaced", 3, 4.0),
    ] {
        let (_, data, _) = STREAMS.into_iter().find(|s| s.0 == stream).unwrap();
        let slices = nal::annex_b_units(data).filter(|u| is_slice(u));
        let lost = slices.map(<[u8]>::as_ptr).nth(lost).unwrap();
        let kept = nal::annex_b_units(data).filter(|u| u.as_ptr() != lost);
        let (frames, errors) = decode_damaged(kept);
        assert_eq!(errors, 0, "{stream}");
        let intact = common::decode(data);
        let (frame, original) = frames
            .iter()
            .zip(&intact)
            .find(|(frame, _)| frame.missing_macroblocks() > 0)
            .unwrap();
        let difference = difference(frame, original);
        assert!(difference < limit, "{stream}: {difference}");
    }
}

#[test]
fn redundant_slices_replace_lost_ones() {
    let (_, stream, _) = STREAMS
        .into_iter()
        .find(|s| s.0 == "random-groups")
        .unwrap();
    let intact = common::decode(stream);
    // For each slice whether it is a redundant one, its picture and its first
    // macroblock. Each picture has its own picture parameter set.
    let (mut sps, mut pps, mut picture) = (None, None, 0);
    let mut slices = Vec::new();
    for unit in nal::annex_b_units(stream) {
        let nal = NalUnit::parse(unit).unwrap();
        slices.push(match nal.kind {
            NalType::Sps => {
                sps = Some(Sps::parse(&nal.rbsp).unwrap());
                None
            }
            NalType::Pps => {
                pps = Some(Pps::parse(&nal.rbsp, |_| 1).unwrap());
                picture += 1;
                None
            }
            _ => {
                let (sps, pps) = (sps.as_ref().unwrap(), pps.as_ref().unwrap());
                let (header, _) = SliceHeader::parse(&nal, sps, pps).unwrap();
                let is_copy = header.redundant_pic_cnt > 0;
                Some((is_copy, picture, header.first_mb_in_slice))
            }
        });
    }
    let has_copy = |slice: &Option<(bool, u32, u32)>| {
        slice.is_some_and(|(is_copy, picture, first)| {
            !is_copy && slices.contains(&Some((true, picture, first)))
        })
    };
    let units = || nal::annex_b_units(stream).zip(&slices);
    assert!(slices.iter().filter(|slice| has_copy(slice)).count() > 40);

    // Every slice with a copy is lost.
    let kept = || {
        units()
            .filter(|(_, slice)| !has_copy(slice))
            .map(|(u, _)| u)
    };
    let (frames, errors) = decode_damaged(kept());
    assert_eq!(errors, 0);
    assert!(frames == intact);
    assert!(decode_with_threads(kept(), 2) == intact);

    // They end early.
    let cut = || {
        units().map(|(unit, slice)| match has_copy(slice) {
            true => &unit[..unit.len() * 2 / 3],
            false => unit,
        })
    };
    let (frames, errors) = decode_damaged(cut());
    assert!(errors > 0);
    assert!(frames == intact);
    assert!(decode_with_threads(cut(), 2) == intact);
}

#[test]
fn half_a_pair_is_filled_in() {
    let (_, stream, _) = STREAMS.into_iter().find(|s| s.0 == "interlaced").unwrap();
    let units: Vec<_> = nal::annex_b_units(stream).collect();
    let slices: Vec<_> = (0..units.len()).filter(|&i| is_slice(units[i])).collect();
    let intact = common::decode(stream);
    // A slice of the second picture ends early.
    let cut = slices[3];
    let mut has_half = false;
    for end in (20..units[cut].len()).step_by(7) {
        let mut units = units.clone();
        units[cut] = &units[cut][..end];
        let (frames, _) = decode_damaged(units);
        let (frame, original) = frames
            .iter()
            .zip(&intact)
            .find(|(frame, _)| frame.missing_macroblocks() > 0)
            .unwrap();
        has_half |= frame.missing_macroblocks() % 2 == 1;
        // The less is missing, the smaller it is.
        let limit = 1.0 + 0.25 * frame.missing_macroblocks() as f64;
        let difference = difference(frame, original);
        assert!(difference < limit, "{end}: {difference}");
    }
    assert!(has_half);
}

#[test]
fn a_missing_field_is_filled_in() {
    let (_, stream, _) = STREAMS
        .into_iter()
        .find(|s| s.0 == "random-fields")
        .unwrap();
    // The stream ends before the second field of its last such frame. Each
    // picture has its own picture parameter set.
    let mut units: Vec<_> = nal::annex_b_units(stream).collect();
    let sps = Sps::parse(&NalUnit::parse(units[0]).unwrap().rbsp).unwrap();
    let is_field = |pair: &[&[u8]]| {
        let [pps, slice] = [0, 1].map(|i| NalUnit::parse(pair[i]).unwrap());
        pps.kind == NalType::Pps && {
            let pps = Pps::parse(&pps.rbsp, |_| 1).unwrap();
            let (header, _) = SliceHeader::parse(&slice, &sps, &pps).unwrap();
            header.field_pic_flag
        }
    };
    let last = units.windows(2).rposition(is_field).unwrap();
    units.truncate(last);
    for threads in [0, 2] {
        let damaged = decode_with_threads(units.iter().copied(), threads);
        let is_incomplete = |frame: &&Frame| frame.missing_macroblocks() > 0;
        let incomplete: Vec<_> = damaged.iter().filter(is_incomplete).collect();
        let [half] = incomplete[..] else {
            panic!("{} frames are incomplete", incomplete.len());
        };
        assert_eq!(half.missing_macroblocks(), 6 * 6 / 2);
        let rows: Vec<_> = luma(half).collect();
        assert!(rows.chunks(2).all(|pair| pair[0] == pair[1]));
    }
}

#[test]
fn repeated_slices_change_nothing() {
    for (name, stream, _) in STREAMS {
        let units = nal::annex_b_units(stream);
        let doubled = units.flat_map(|u| std::iter::repeat_n(u, 1 + usize::from(is_slice(u))));
        let (frames, errors) = decode_damaged(doubled);
        assert_eq!(errors, 0, "{name}");
        assert!(frames == common::decode(stream), "{name}");
    }
}

#[test]
fn a_lost_frame_damages_the_ones_after_it() {
    let (_, stream, _) = STREAMS[3];
    let intact = common::decode(stream);
    let units: Vec<_> = nal::annex_b_units(stream).collect();
    // The second picture. There is an IDR picture every six frames.
    let first = 2 + units.iter().skip(2).position(|u| u[0] & 0x1f == 1).unwrap();
    let kept = units[..first].iter().chain(&units[first + 2..]);
    let (frames, errors) = decode_damaged(kept.copied());
    assert_eq!(errors, 0);
    assert_eq!(frames.len(), intact.len() - 1);
    assert!(frames[0] == intact[0]);
    assert!(frames[1..5].iter().any(|f| f.is_damaged()));
    assert!(frames[5..] == intact[6..]);
}

#[test]
fn damaged_streams_do_not_panic() {
    let mut state = 1u32;
    let mut random = |below: usize| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as usize % below
    };
    for (_, stream, _) in STREAMS {
        for round in 0..20 {
            let mut damaged = stream.to_vec();
            if round % 4 == 0 {
                damaged.truncate(random(stream.len()));
            }
            for _ in 0..round % 12 {
                // Every third round hits the parameter sets and first header.
                let range = if round % 3 == 0 { 60 } else { damaged.len() };
                if let Some(byte) = damaged.get_mut(random(range.max(1))) {
                    *byte ^= 1 << random(8);
                }
            }
            decode_damaged(nal::annex_b_units(&damaged));
        }
    }
}

#[test]
fn headers_of_random_bytes_do_not_panic() {
    let mut state = 7u32;
    let mut valid = [0; 3];
    for _ in 0..20_000 {
        let mut bytes = [0u8; 48];
        for byte in &mut bytes {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            // Mostly ones, which stand for small values.
            *byte = (state >> 24 | state >> 16) as u8;
        }
        bytes[0] = [66, 77, 100, 244][(state >> 9) as usize % 4];
        let Ok(sps) = Sps::parse(&bytes) else {
            continue;
        };
        valid[0] += 1;
        let Ok(pps) = Pps::parse(&bytes[9..], |_| sps.chroma_format_idc) else {
            continue;
        };
        valid[1] += 1;
        let nal = NalUnit::parse(&[&[0x41], &bytes[20..]].concat()).unwrap();
        valid[2] += usize::from(SliceHeader::parse(&nal, &sps, &pps).is_ok());
    }
    assert!(valid.iter().all(|&n| n > 50), "{valid:?}");
}

#[test]
fn missing_parameter_sets_and_unsupported_features_are_errors() {
    use r264_tracer::Error;

    let mut decoder = Decoder::new();
    let (_, stream, _) = STREAMS[0];
    let slice = nal::annex_b_units(stream).find(|u| is_slice(u)).unwrap();
    assert_eq!(decoder.decode_nal(slice), Err(Error::MissingParameterSet));
    assert!(matches!(
        decoder.decode_nal(&[2, 0x80]),
        Err(Error::Unsupported(_))
    ));
    decoder.flush();
    assert!(decoder.next_frame().is_none());

    // The same 4:4:4 stream, but with `separate_colour_plane_flag`.
    let (_, stream, _) = STREAMS.into_iter().find(|s| s.0 == "high10-444").unwrap();
    for unit in nal::annex_b_units(stream) {
        let mut unit = unit.to_vec();
        if unit[0] & 31 == 7 {
            unit[4] |= 2;
        }
        let result = decoder.decode_nal(&unit);
        let expected = Error::Unsupported("separately coded colour planes");
        assert_eq!(result.err(), is_slice(&unit).then_some(expected));
    }
    decoder.flush();
    assert!(decoder.next_frame().is_none());
}
