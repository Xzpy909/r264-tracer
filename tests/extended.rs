//! Features that hardly any video uses: SP and SI slices, data partitioning, colour
//! planes that are coded separately, and alpha planes.

mod common;

use r264_tracer::{ChromaFormat, Decoder, Error, Frame, nal};

macro_rules! stream {
    ($name:literal) => {
        (
            $name,
            include_bytes!(concat!("data/", $name, ".h264")).as_slice(),
            include_str!(concat!("data/", $name, ".crc32")),
        )
    };
}

type Stream = (&'static str, &'static [u8], &'static str);

/// SP slices of both kinds: such that others can lead to the same picture, and those
/// others.
const SWITCHING: Stream = stream!("switching");
/// SI slices, with and without macroblocks of their own type.
const SWITCHING_INTRA: Stream = stream!("switching-intra");
/// SP slices with field and frame macroblocks and with intra ones.
const SWITCHING_PAIRS: Stream = stream!("switching-pairs");
const PARTITIONS_FIELDS: Stream = stream!("partitions-fields");
/// With `constrained_intra_pred_flag`.
const PARTITIONS_PAIRS: Stream = stream!("partitions-pairs");
/// With scaling lists that are not the same for each plane.
const PLANES: Stream = stream!("planes");
/// The slices of the planes are mixed.
const PLANES_FIELDS: Stream = stream!("planes-fields");
/// 8-bit video with 10 bits of opacity.
const ALPHA_FIELDS: Stream = stream!("alpha-fields");

const STREAMS: [Stream; 8] = [
    SWITCHING,
    SWITCHING_INTRA,
    SWITCHING_PAIRS,
    PARTITIONS_FIELDS,
    PARTITIONS_PAIRS,
    PLANES,
    PLANES_FIELDS,
    ALPHA_FIELDS,
];

const PARTITION_A: u8 = 2;
const PARTITION_B: u8 = 3;
const PARTITION_C: u8 = 4;
const ALPHA_SLICE: u8 = 19;

fn kind(unit: &[u8]) -> u8 {
    unit[0] & 0x1f
}

fn is_slice(unit: &[u8]) -> bool {
    matches!(kind(unit), 1..=5 | ALPHA_SLICE)
}

/// Decodes whatever can be decoded, with and without threads. Returns the frames and the
/// error count.
fn decode<'a>(units: impl Iterator<Item = &'a [u8]> + Clone) -> (Vec<Frame>, usize) {
    let decode = |mut decoder: Decoder| {
        decoder.decode_alpha(true);
        let is_error = |unit: &&[u8]| decoder.decode_nal(unit).is_err();
        let errors = units.clone().filter(is_error).count();
        decoder.flush();
        let frames: Vec<_> = std::iter::from_fn(|| decoder.next_frame()).collect();
        (frames, errors)
    };
    let (frames, errors) = decode(Decoder::new());
    let with_threads = decode(Decoder::with_threads(3)).0;
    assert!(with_threads == frames, "threads make a difference");
    (frames, errors)
}

fn difference(a: &Frame, b: &Frame) -> f64 {
    let (a, b) = (common::raw(a), common::raw(b));
    let sum: u64 = a
        .iter()
        .zip(&b)
        .map(|(&a, &b)| u64::from(a.abs_diff(b)))
        .sum();
    sum as f64 / a.len() as f64
}

#[test]
fn frames_match_the_reference() {
    for (name, stream, checksums) in STREAMS {
        let (frames, errors) = decode(nal::annex_b_units(stream));
        assert_eq!(errors, 0, "{name}");
        assert!(frames.iter().all(|frame| !frame.is_damaged()), "{name}");
        let checksum = |frame: &Frame| format!("{:08x}", common::crc32(&common::raw(frame)));
        let actual: Vec<_> = frames.iter().map(checksum).collect();
        let expected: Vec<_> = checksums.lines().collect();
        assert_eq!(actual, expected, "{name}");
    }
}

#[test]
fn damaged_streams_do_not_panic() {
    for (_, stream, _) in STREAMS {
        let units: Vec<_> = nal::annex_b_units(stream).collect();
        let slices = (0..units.len()).filter(|&i| is_slice(units[i]));
        for (round, damaged) in slices.enumerate() {
            let mut unit = units[damaged].to_vec();
            let at = (1 + round * 7) % unit.len();
            unit[at] ^= 1 << (round % 8);
            let with_error = units
                .iter()
                .enumerate()
                .map(|(i, other)| match i == damaged {
                    true => &unit[..],
                    false => other,
                });
            decode(with_error);
            decode(
                (units.iter().enumerate()).filter_map(|(i, unit)| (i != damaged).then_some(*unit)),
            );
        }
    }
}

#[test]
fn motion_survives_the_loss_of_partitions() {
    for (name, stream, _) in [PARTITIONS_FIELDS, PARTITIONS_PAIRS] {
        let without = |lost: &'static [u8]| {
            let units = nal::annex_b_units(stream);
            let (frames, errors) = decode(units.filter(|unit| !lost.contains(&kind(unit))));
            assert_eq!(errors, 0, "{name}");
            frames
        };
        let whole = without(&[]);
        for lost in [
            &[PARTITION_B][..],
            &[PARTITION_C],
            &[PARTITION_B, PARTITION_C],
        ] {
            let frames = without(lost);
            assert_eq!(frames.len(), whole.len(), "{name}");
            // The first one is an IDR picture at least in part, which cannot have partitions.
            for (i, frame) in frames.iter().enumerate().skip(1) {
                assert!(frame.is_damaged(), "{name}: {i}");
                let missing = frame.missing_macroblocks();
                assert!(missing < 12, "{name}: {i} lacks {missing}");
                // Nothing but the levels of inter macroblocks is in partition C. If what
                // comes later in B does not depend on it, no macroblock is lost.
                if name == PARTITIONS_PAIRS.0 && lost == [PARTITION_C] {
                    assert_eq!(missing, 0, "{name}: {i}");
                }
            }
            // The motion still makes it better than no change at all.
            let (last, expected) = (frames.last().unwrap(), whole.last().unwrap());
            let still = difference(&whole[0], expected);
            assert!(difference(last, expected) < 0.9 * still, "{name}");
        }
    }
}

#[test]
fn partitions_need_their_slice() {
    let (_, stream, _) = PARTITIONS_FIELDS;
    let units = nal::annex_b_units(stream);
    let mut decoder = Decoder::new();
    for unit in units.filter(|unit| kind(unit) != PARTITION_A) {
        let expected = match kind(unit) {
            PARTITION_B | PARTITION_C => Err(Error::Invalid("slice_id")),
            _ => Ok(()),
        };
        assert_eq!(decoder.decode_nal(unit), expected);
    }
}

#[test]
fn planes_do_not_depend_on_each_other() {
    let plane_of = |unit: &[u8]| {
        // After three Exp-Golomb codes.
        let bit = |at: usize| usize::from(unit[1 + at / 8] >> (7 - at % 8) & 1);
        let mut at = 0;
        for _ in 0..3 {
            let zeros = (at..).take_while(|&at| bit(at) == 0).count();
            at += 2 * zeros + 1;
        }
        2 * bit(at) + bit(at + 1)
    };
    let row = |frame: &Frame, plane: usize| frame.rows(plane).unwrap().flatten().copied().collect();
    for (name, stream, _) in [PLANES, PLANES_FIELDS] {
        let units = nal::annex_b_units(stream);
        let (whole, _) = decode(units.clone());
        assert_eq!(whole[0].chroma_format(), ChromaFormat::Yuv444);
        assert_eq!(whole[0].plane_size(2), (96, 64));
        assert!(whole[0].views().is_empty());
        for lost in 0..3 {
            let kept = |unit: &&[u8]| !is_slice(unit) || plane_of(unit) != lost;
            let (frames, errors) = decode(units.clone().filter(kept));
            assert_eq!((frames.len(), errors), (whole.len(), 0), "{name}");
            for (frame, whole) in frames.iter().zip(&whole) {
                assert!(frame.is_damaged(), "{name}");
                assert_eq!(frame.missing_macroblocks(), 24, "{name}");
                for plane in 0..3 {
                    let (actual, expected): (Vec<u8>, Vec<u8>) =
                        (row(frame, plane), row(whole, plane));
                    assert_eq!(actual == expected, plane != lost, "{name}: {plane}");
                }
            }
        }
    }
}

#[test]
fn alpha_comes_with_its_frame() {
    let (_, stream, _) = ALPHA_FIELDS;
    let units = nal::annex_b_units(stream);
    let (frames, _) = decode(units.clone());
    let checksums = frames.iter().map(|frame| {
        let alpha = frame.alpha().unwrap();
        assert_eq!(alpha.bit_depth(), 10);
        assert!(!alpha.is_premultiplied() && !alpha.is_damaged());
        assert!(frame.views().is_empty());
        let values = alpha.to_u16();
        let rounded = values
            .iter()
            .map(|&value| ((u32::from(value) * 255 + 32767) / 65535) as u8);
        let differs = |(a, b): (u8, &u8)| a.abs_diff(*b) > 1;
        assert!(!rounded.zip(&alpha.to_bytes()).any(differs));
        let bytes: Vec<_> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        format!("{:08x}", common::crc32(&bytes))
    });
    let expected = include_str!("data/alpha-fields-opacity.crc32").lines();
    assert!(checksums.eq(expected));

    // Without asking for it, there is only the picture.
    let plain = common::decode(stream);
    assert_eq!(plain.len(), frames.len());
    for (plain, frame) in plain.iter().zip(&frames) {
        assert!(plain.alpha().is_none());
        assert!(common::raw(plain) == common::raw(frame));
    }

    // Losses in one do not touch the other.
    let mut count = 0;
    let first_alpha = units.clone().filter(|unit| {
        count += usize::from(kind(unit) == ALPHA_SLICE);
        kind(unit) != ALPHA_SLICE || count != 2
    });
    let units: Vec<_> = first_alpha.collect();
    let (damaged, _) = decode(units.into_iter());
    assert!(damaged[0].alpha().unwrap().is_damaged());
    assert!(damaged.iter().all(|frame| !frame.is_damaged()));
}
