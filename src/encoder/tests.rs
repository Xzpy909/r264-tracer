//! Encodes moving pictures and checks that the decoder gets exactly those that the
//! encoder predicts from.

use super::*;
use crate::nal::annex_b_units;
use crate::picture::Kind;
use crate::{Decoder, Frame, StreamInfo};

/// A picture with edges, gradients and noise that moves by a few samples each time.
fn picture(width: usize, height: usize, number: usize, noise: u32) -> Vec<u8> {
    let mut seed = number as u32 + 1;
    let mut random = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed >> 8
    };
    let mut out = Vec::new();
    for plane in 0..3 {
        let shift = usize::from(plane > 0);
        let moved = (number * 4) >> shift;
        for y in 0..height >> shift {
            for x in 0..width >> shift {
                let (u, v) = (x + moved, y + moved / 2);
                let is_inside = (u / 13 + v / 17 + plane) % 3 == 0;
                let value = if is_inside {
                    200
                } else {
                    40 + (u * 3 + v) % 90
                };
                let noise = random() % (2 * noise + 1);
                out.push((value as u32 + noise).min(255) as u8);
            }
        }
    }
    out
}

fn decode(data: &[u8], decoder: &mut Decoder) -> Option<Frame> {
    for unit in annex_b_units(data) {
        decoder.decode_nal(unit).unwrap();
    }
    decoder.next_frame()
}

/// Encodes a few frames and returns how many bytes they have.
fn check(settings: &Settings, images: impl Iterator<Item = Vec<u8>>) -> usize {
    let Settings { width, height, .. } = *settings;
    let mut encoder = Encoder::new(settings.clone()).unwrap();
    let mut decoder = Decoder::new();
    let mut len = 0;
    // The decoder gives a frame out when the next one starts.
    let mut expected = None;
    let compare = |frame: Option<Frame>, expected: &Option<View>| {
        let (Some(frame), Some(expected)) = (frame, expected) else {
            panic!("a frame is missing");
        };
        assert!(!frame.is_damaged());
        assert_eq!((frame.width(), frame.height()), (width, height));
        for plane in 0..3 {
            let rows = frame.rows(plane).unwrap();
            for (y, row) in rows.enumerate() {
                let reference = &expected.samples::<u8>(plane, y)[..row.len()];
                assert!(row == reference, "{settings:?}, plane {plane}, row {y}");
            }
        }
    };
    for (i, image) in images.enumerate() {
        let image = Image::from_i420(&image, width, height).unwrap();
        encoder.encode(&image, i as i64).unwrap();
        let packet = encoder.next_packet().unwrap();
        assert_eq!(packet.timestamp, i as i64);
        let is_key_frame = i as u32 % settings.key_frame_interval == 0;
        assert_eq!(packet.is_key_frame, is_key_frame);
        len += packet.data.len();
        let frame = decode(&packet.data, &mut decoder);
        if expected.is_some() {
            compare(frame, &expected);
        }
        expected = encoder.references.first().map(|r| r.view.clone());
    }
    decoder.flush();
    compare(decoder.next_frame(), &expected);
    len
}

#[test]
fn the_decoder_gets_the_same_pictures() {
    for (width, height) in [(16, 16), (64, 48), (150, 86), (2, 2)] {
        for quantizer in [0, 7, 16, 23, 30, 40, 51] {
            for noise in [0, 12, 255] {
                let mut settings = Settings::new(width, height);
                settings.quantizer = quantizer;
                settings.key_frame_interval = 5;
                settings.reference_frames = 1 + quantizer % 4;
                let images = (0..7).map(|i| picture(width, height, i, noise));
                check(&settings, images);
            }
        }
    }
}

/// Without this, the other tests could pass because the encoder never chooses
/// something.
#[test]
fn all_kinds_of_macroblocks_are_used() {
    let mut found = [false; 8];
    for noise in [0, 12] {
        let mut encoder = Encoder::new(Settings::new(320, 176)).unwrap();
        for number in 0..8 {
            let image = picture(320, 176, number, noise);
            let image = Image::from_i420(&image, 320, 176).unwrap();
            encoder.encode(&image, 0).unwrap();
            let view = &encoder.references[0].view;
            for mb in (0..220).map(|i| view.picture.macroblock(i)) {
                let is_inter = mb.kind == Kind::Inter;
                let vectors = &mb.vectors[0];
                let is_divided = |first: usize| vectors[first] != vectors[first + 5];
                for (found, is_kind) in found.iter_mut().zip([
                    mb.kind == Kind::Intra4x4,
                    mb.kind == Kind::Intra8x8,
                    mb.kind == Kind::Intra16x16,
                    mb.kind == Kind::Skipped,
                    is_inter && mb.transform_8x8,
                    is_inter && !mb.transform_8x8 && mb.coded_block_pattern & 15 != 0,
                    is_inter && mb.ref_idx[0].iter().any(|&index| index > 1),
                    is_inter && [0, 2, 8, 10].into_iter().any(is_divided),
                ]) {
                    *found |= is_kind;
                }
            }
        }
    }
    assert_eq!(found, [true; 8]);
}

#[test]
fn noise_does_not_get_larger() {
    // The standard limits the bits of a macroblock. Beyond that, its samples have to
    // be stored as they are.
    let mut settings = Settings::new(64, 64);
    settings.quantizer = 0;
    let mut encoder = Encoder::new(settings.clone()).unwrap();
    for number in 0..2 {
        let image = picture(64, 64, number, 127);
        let image = Image::from_i420(&image, 64, 64).unwrap();
        encoder.encode(&image, 0).unwrap();
        assert!(encoder.next_packet().unwrap().data.len() < 16 * 400 + 64);
        let reference = &encoder.references[0].view;
        let is_pcm = |i| reference.picture.macroblock(i).kind == Kind::Pcm;
        assert!((0..16).any(is_pcm));
    }
    check(&settings, (0..3).map(|i| picture(64, 64, i, 127)));
}

#[test]
fn many_frames_without_a_key_frame() {
    // More than frame_num can count to.
    let mut settings = Settings::new(32, 32);
    settings.key_frame_interval = 600;
    check(&settings, (0..300).map(|i| picture(32, 32, i, 1)));
}

#[test]
fn still_pictures_cost_nothing() {
    let settings = Settings::new(320, 176);
    let still = || std::iter::repeat_with(|| picture(320, 176, 0, 5));
    let one = check(&settings, still().take(1));
    let ten = check(&settings, still().take(10));
    assert!((ten - one) / 9 < one / 50, "{one} and {ten} bytes");
}

#[test]
fn moving_pictures_are_cheaper_than_key_frames() {
    let mut settings = Settings::new(320, 176);
    let images = || (0..8).map(|i| picture(320, 176, i, 0));
    let with_motion = check(&settings, images());
    settings.key_frame_interval = 1;
    let without = check(&settings, images());
    assert!(
        with_motion * 3 < without,
        "{with_motion} and {without} bytes"
    );
}

#[test]
fn streams_say_what_they_are() {
    let mut settings = Settings::new(1918, 1078);
    settings.frame_rate = Some((60000, 1001));
    let encoder = Encoder::new(settings).unwrap();
    let sps = [&[0x67], &*encoder.headers.sps].concat();
    let info = StreamInfo::from_nal(&sps).unwrap();
    assert_eq!((info.width(), info.height()), (1918, 1078));
    assert_eq!(info.frame_rate(), Some((60000, 1001)));
}

#[test]
fn wrong_settings_and_images() {
    let error = |change: &dyn Fn(&mut Settings)| {
        let mut settings = Settings::new(64, 64);
        change(&mut settings);
        Encoder::new(settings).err()
    };
    assert_eq!(error(&|_| {}), None);
    assert_eq!(error(&|s| s.width = 63), Some(EncodeError::OddSize));
    assert_eq!(error(&|s| s.height = 0), Some(EncodeError::OddSize));
    assert_eq!(error(&|s| s.width = 1 << 40), Some(EncodeError::TooLarge));
    assert_eq!(
        error(&|s| s.width = usize::MAX - 1),
        Some(EncodeError::TooLarge)
    );
    for (change, name) in [
        ((|s| s.quantizer = 52) as fn(&mut Settings), "quantizer"),
        (|s| s.key_frame_interval = 0, "key_frame_interval"),
        (|s| s.reference_frames = 0, "reference_frames"),
        (|s| s.reference_frames = 17, "reference_frames"),
        (|s| s.frame_rate = Some((0, 1)), "frame_rate"),
        (|s| s.frame_rate = Some((30, 0)), "frame_rate"),
        (|s| s.frame_rate = Some((u32::MAX, 1)), "frame_rate"),
    ] {
        assert_eq!(error(&change), Some(EncodeError::InvalidSetting(name)));
    }

    let data = [0; 64 * 64 * 3 / 2];
    assert!(Image::from_i420(&data[1..], 64, 64).is_err());
    assert!(Image::from_i420(&data, usize::MAX, 2).is_err());
    let image = Image::from_i420(&data, 64, 64).unwrap();
    let mut encoder = Encoder::new(Settings::new(64, 64)).unwrap();
    assert_eq!(encoder.encode(&image, 0), Ok(()));
    let short = Image {
        planes: [image.planes[0], image.planes[1], &data[..1023]],
        ..image
    };
    let narrow = Image {
        strides: [64, 31, 32],
        ..image
    };
    let huge = Image {
        strides: [usize::MAX; 3],
        ..image
    };
    for image in [short, narrow, huge] {
        assert_eq!(encoder.encode(&image, 0), Err(EncodeError::ImageTooSmall));
    }
}

#[test]
fn padding_is_left_out() {
    let image = picture(48, 32, 1, 3);
    let plain = Image::from_i420(&image, 48, 32).unwrap();
    let mut padded = [const { Vec::new() }; 3];
    for (plane, out) in padded.iter_mut().enumerate() {
        for row in plain.planes[plane].chunks(plain.strides[plane]) {
            out.extend_from_slice(row);
            out.extend([99; 7]);
        }
    }
    let packets = [
        plain,
        Image {
            planes: [0, 1, 2].map(|plane| &*padded[plane]),
            strides: plain.strides.map(|stride| stride + 7),
        },
    ]
    .map(|image| {
        let mut encoder = Encoder::new(Settings::new(48, 32)).unwrap();
        encoder.encode(&image, 7).unwrap();
        encoder.next_packet().unwrap()
    });
    assert_eq!(packets[0], packets[1]);
}
