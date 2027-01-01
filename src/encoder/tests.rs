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

/// Takes all packets that are there.
fn packets(encoder: &mut Encoder) -> Vec<Packet> {
    std::iter::from_fn(|| encoder.next_packet()).collect()
}

/// Encodes some images. Their timestamps count from 0.
fn encode(encoder: &mut Encoder, images: impl Iterator<Item = Vec<u8>>) -> Vec<Packet> {
    let Settings { width, height, .. } = encoder.settings;
    for (i, image) in images.enumerate() {
        let image = Image::from_i420(&image, width, height).unwrap();
        encoder.encode(&image, i as i64).unwrap();
    }
    encoder.flush();
    packets(encoder)
}

/// Encodes some images and checks what comes out of the decoder. Returns how many
/// bytes they have.
fn check(settings: &Settings, images: impl Iterator<Item = Vec<u8>>) -> usize {
    let Settings { width, height, .. } = *settings;
    let mut encoder = Encoder::new(settings.clone()).unwrap();
    let packets = encode(&mut encoder, images);
    let mut decoder = Decoder::new();
    let mut frames: Vec<Frame> = Vec::new();
    for packet in &packets {
        if settings.lookahead == 0 {
            let is_key_frame = packet.timestamp as u32 % settings.key_frame_interval == 0;
            assert_eq!(packet.is_key_frame, is_key_frame);
        }
        for unit in annex_b_units(&packet.data) {
            decoder.decode_nal(unit).unwrap();
        }
        frames.extend(std::iter::from_fn(|| decoder.next_frame()));
    }
    decoder.flush();
    frames.extend(std::iter::from_fn(|| decoder.next_frame()));
    assert_eq!(frames.len(), encoder.results.len());
    for (i, frame) in frames.iter().enumerate() {
        let expected = &encoder.results[&(i as i64)];
        assert!(!frame.is_damaged());
        assert_eq!((frame.width(), frame.height()), (width, height));
        for plane in 0..3 {
            let rows = frame.rows(plane).unwrap();
            for (y, row) in rows.enumerate() {
                let reference = &expected.samples::<u8>(plane, y)[..row.len()];
                assert!(
                    row == reference,
                    "{settings:?}, frame {i}, plane {plane}, row {y}"
                );
            }
        }
    }
    packets.iter().map(|packet| packet.data.len()).sum()
}

#[test]
fn the_decoder_gets_the_same_pictures() {
    for (width, height) in [(16, 16), (64, 48), (150, 86), (2, 2)] {
        for quantizer in [0, 7, 16, 23, 30, 40, 51] {
            for noise in [0, 12, 255] {
                let mut settings = Settings::new(width, height);
                settings.rate_control = RateControl::Quantizer(quantizer);
                settings.key_frame_interval = 5;
                settings.reference_frames = 1 + quantizer % 4;
                settings.b_frames = quantizer % 5;
                let images = (0..8).map(|i| picture(width, height, i, noise));
                check(&settings, images);
            }
        }
    }
}

/// A picture that gets darker or brighter, from 0 to 64.
fn faded(mut picture: Vec<u8>, brightness: usize) -> Vec<u8> {
    let luma = picture.len() / 3 * 2;
    for (i, sample) in picture.iter_mut().enumerate() {
        let black = if i < luma { 16 } else { 128 };
        *sample = (black + (i32::from(*sample) - black) * brightness as i32 / 64) as u8;
    }
    picture
}

#[test]
fn b_frames_in_all_numbers() {
    for b_frames in 0..=16 {
        for reference_frames in [1, 2, 5] {
            let mut settings = Settings::new(48, 32);
            settings.b_frames = b_frames;
            settings.reference_frames = reference_frames;
            settings.key_frame_interval = 41;
            settings.lookahead = [0, 7, 30][b_frames as usize % 3];
            check(&settings, (0..60).map(|i| picture(48, 32, i, 3)));
        }
    }
}

#[test]
fn b_frames_come_after_the_next_frame() {
    let mut settings = Settings::new(16, 16);
    settings.key_frame_interval = 7;
    settings.lookahead = 0;
    let mut encoder = Encoder::new(settings).unwrap();
    let images = (0..10).map(|i| picture(16, 16, i, 0));
    let packets = encode(&mut encoder, images);
    let order: Vec<_> = packets.iter().map(|packet| packet.timestamp).collect();
    assert_eq!(order, [0, 4, 2, 1, 3, 6, 5, 7, 9, 8]);
    // Those that nothing is predicted from say so.
    let is_reference = |packet: &Packet| packet.data[4] >> 5 > 0;
    let others = packets.iter().filter(|packet| !is_reference(packet));
    let others: Vec<_> = others.map(|packet| packet.timestamp).collect();
    assert_eq!(others, [1, 3, 5, 8]);
}

#[test]
fn large_pictures_have_fewer_b_frames() {
    let headers = |width, height| {
        let mut settings = Settings::new(width, height);
        settings.b_frames = 15;
        Headers::new(&settings).unwrap()
    };
    let small = headers(640, 360);
    assert_eq!((small.kept, small.b_frames, small.b_levels), (5, 15, 3));
    let large = headers(1920, 1088);
    assert_eq!((large.kept, large.b_frames, large.b_levels), (4, 15, 2));
}

/// Without this, the other tests could pass because the encoder never chooses
/// something.
#[test]
fn all_kinds_of_macroblocks_are_used() {
    let mut found = [false; 18];
    for (noise, b_frames) in [(0, 0), (12, 0), (0, 3), (12, 3)] {
        let mut settings = Settings::new(320, 176);
        settings.b_frames = b_frames;
        settings.lookahead = 0;
        let mut encoder = Encoder::new(settings).unwrap();
        encode(&mut encoder, (0..9).map(|i| picture(320, 176, i, noise)));
        for (number, view) in &encoder.results {
            let is_b = b_frames > 0 && number % 4 > 0;
            for mb in (0..220).map(|i| view.picture.macroblock(i)) {
                let is_inter = mb.kind == Kind::Inter;
                let is_divided = |block: usize| {
                    let vectors = &mb.vectors[0];
                    vectors[block] != vectors[block + 5]
                };
                let uses = |list: usize, block: usize| mb.ref_idx[list][block] >= 0;
                let b = is_b && is_inter;
                let uses_both = uses(0, 0) && uses(1, 0);
                for (found, is_kind) in found.iter_mut().zip([
                    mb.kind == Kind::Intra4x4,
                    mb.kind == Kind::Intra8x8,
                    mb.kind == Kind::Intra16x16,
                    !is_b && mb.kind == Kind::Skipped,
                    is_inter && mb.transform_8x8,
                    is_inter && !mb.transform_8x8 && mb.coded_block_pattern & 15 != 0,
                    is_inter && mb.ref_idx[0].iter().any(|&index| index > 1),
                    !is_b && [0, 2, 8, 10].into_iter().any(is_divided),
                    is_b && mb.is_intra(),
                    is_b && mb.kind == Kind::Skipped,
                    is_b && mb.kind == Kind::Direct,
                    b && mb.is_uniform && !uses(1, 0),
                    b && mb.is_uniform && !uses(0, 0),
                    b && mb.is_uniform && uses_both,
                    b && uses_both && !(uses(0, 3) && uses(1, 3)),
                    b && mb.direct_blocks != 0,
                    b && mb.direct_blocks == 0 && !mb.is_uniform,
                    b && mb.ref_idx[1].iter().any(|&index| index > 0),
                ]) {
                    *found |= is_kind;
                }
            }
        }
    }
    assert_eq!(found, [true; 18]);
}

#[test]
fn fades_are_cheap() {
    let size = |fades: bool, b_frames: u8| {
        let mut settings = Settings::new(160, 96);
        settings.b_frames = b_frames;
        let images = (0..12).map(|i| {
            let brightness = if fades { 64 - 4 * i } else { 64 };
            faded(picture(160, 96, i, 2), brightness)
        });
        check(&settings, images)
    };
    for b_frames in [0, 2] {
        let [fading, steady] = [true, false].map(|fades| size(fades, b_frames));
        assert!(fading < steady * 5 / 4, "{fading} and {steady} bytes");
    }
    // From black, and to many times the contrast.
    let images = (0..8).map(|i| faded(picture(64, 64, 0, 2), i * i));
    check(&Settings::new(64, 64), images);
}

#[test]
fn two_macroblocks_do_not_have_too_many_vectors() {
    // So many frames need a high level, where that matters. The encoder checks it for
    // each macroblock.
    let mut settings = Settings::new(64, 48);
    settings.frame_rate = Some((10_000, 1));
    settings.rate_control = RateControl::Quantizer(2);
    settings.b_frames = 1;
    let encoder = Encoder::new(settings.clone()).unwrap();
    assert_eq!(encoder.headers.level.vectors_in_two(), 16);
    check(&settings, (0..5).map(|i| picture(64, 48, i * i, 9)));
}

#[test]
fn noise_does_not_get_larger() {
    // The standard limits the bits of a macroblock. Beyond that, its samples have to
    // be stored as they are.
    let mut settings = Settings::new(64, 64);
    settings.rate_control = RateControl::Quantizer(0);
    let mut encoder = Encoder::new(settings.clone()).unwrap();
    let images = || (0..5).map(|i| picture(64, 64, i, 127));
    for packet in encode(&mut encoder, images()) {
        assert!(packet.data.len() < 16 * 400 + 64);
        let picture = &encoder.results[&packet.timestamp].picture;
        assert!((0..16).any(|i| picture.macroblock(i).kind == Kind::Pcm));
    }
    check(&settings, images());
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
    let mut settings = Settings::new(320, 176);
    settings.rate_control = RateControl::Quantizer(23);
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

fn limit(bits_per_second: u32, buffer: u32) -> MaxBitrate {
    MaxBitrate {
        bits_per_second,
        buffer,
    }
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
        (
            (|s| s.rate_control = RateControl::Quantizer(52)) as fn(&mut Settings),
            "rate_control",
        ),
        (
            |s| s.rate_control = RateControl::Quality(f32::NAN),
            "rate_control",
        ),
        (|s| s.rate_control = RateControl::Bitrate(0), "rate_control"),
        (|s| s.rate_control = RateControl::Bitrate(1), "frame_rate"),
        (|s| s.max_bitrate = Some(limit(0, 1)), "max_bitrate"),
        (|s| s.max_bitrate = Some(limit(1, 1)), "frame_rate"),
        (|s| s.lookahead = 251, "lookahead"),
        (|s| s.key_frame_interval = 0, "key_frame_interval"),
        (|s| s.reference_frames = 0, "reference_frames"),
        (|s| s.reference_frames = 17, "reference_frames"),
        (|s| s.b_frames = 17, "b_frames"),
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
        encoder.flush();
        encoder.next_packet().unwrap()
    });
    assert_eq!(packets[0], packets[1]);
}

/// Scenes of some frames that have little in common.
fn scenes(frames: usize, count: usize) -> impl Iterator<Item = Vec<u8>> {
    (0..count).map(move |i| {
        let scene = i / frames;
        let mut picture = picture(160, 96, i % frames, [2, 9, 0][scene % 3]);
        for (at, sample) in picture[..160 * 96].iter_mut().enumerate() {
            // This moves in the same way.
            let (x, y) = (at % 160 + i % frames * 4, at / 160 + i % frames * 2);
            let (x, y) = (x / (5 + 3 * scene), y / (4 + 5 * scene % 7));
            *sample ^= (x * 37 + y * 91 + x * y * 53) as u8;
        }
        picture
    })
}

#[test]
fn new_scenes_start_with_key_frames() {
    let mut encoder = Encoder::new(Settings::new(160, 96)).unwrap();
    let packets = encode(&mut encoder, scenes(11, 50));
    let keys = packets.iter().filter(|packet| packet.is_key_frame);
    let keys: Vec<_> = keys.map(|packet| packet.timestamp).collect();
    assert_eq!(keys, [0, 11, 22, 33, 44]);
    check(&Settings::new(160, 96), scenes(11, 50));
}

#[test]
fn packets_wait_for_the_lookahead() {
    let mut settings = Settings::new(16, 16);
    settings.lookahead = 9;
    let mut encoder = Encoder::new(settings).unwrap();
    for number in 0..10 {
        assert_eq!(encoder.next_packet(), None);
        let image = picture(16, 16, number, 0);
        let image = Image::from_i420(&image, 16, 16).unwrap();
        encoder.encode(&image, number as i64).unwrap();
    }
    assert_eq!(packets(&mut encoder).len(), 1);
    encoder.flush();
    assert_eq!(packets(&mut encoder).len(), 9);
    // Nothing is left that could come twice.
    encoder.flush();
    assert_eq!(packets(&mut encoder).len(), 0);
}

#[test]
fn bit_rates_are_reached() {
    for lookahead in [0, 20] {
        for bits_per_second in [200_000, 1_200_000] {
            let mut settings = Settings::new(160, 96);
            settings.frame_rate = Some((25, 1));
            settings.lookahead = lookahead;
            settings.rate_control = RateControl::Bitrate(bits_per_second);
            let bits = 8 * check(&settings, scenes(40, 250));
            let wanted = bits_per_second as usize * 10;
            assert!(
                bits.abs_diff(wanted) < wanted / 8,
                "{lookahead}: {bits} instead of {wanted} bits"
            );
        }
    }
}

#[test]
fn the_buffer_never_runs_empty() {
    let max = limit(300_000, 150_000);
    for rate_control in [RateControl::Quality(15.0), RateControl::Bitrate(250_000)] {
        for lookahead in [0, 25] {
            let mut settings = Settings::new(160, 96);
            settings.frame_rate = Some((25, 1));
            settings.lookahead = lookahead;
            settings.rate_control = rate_control;
            settings.max_bitrate = Some(max);
            check(&settings, scenes(15, 100));
            let mut encoder = Encoder::new(settings).unwrap();
            let mut fill = 0.9 * f64::from(max.buffer);
            for packet in encode(&mut encoder, scenes(15, 100)) {
                fill -= 8.0 * packet.data.len() as f64;
                assert!(fill >= 0.0, "{rate_control:?} at {}", packet.timestamp);
                fill = (fill + f64::from(max.bits_per_second) / 25.0).min(max.buffer.into());
            }
        }
    }
}
