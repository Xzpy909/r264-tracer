//! Encodes moving pictures and checks that the decoder gets exactly those that the
//! encoder predicts from.

use std::panic::{self, AssertUnwindSafe};

use super::interpolated::Margins;
use super::*;
use crate::cavlc::LONGEST_PREFIX;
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
    let Settings { width, height, .. } = encoder.common.settings;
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
    let packets = checked(Encoder::new(settings.clone()).unwrap(), images);
    packets.iter().map(|packet| packet.data.len()).sum()
}

/// The same with an encoder that is ready. Returns the packets.
fn checked(mut encoder: Encoder, images: impl Iterator<Item = Vec<u8>>) -> Vec<Packet> {
    let packets = encode(&mut encoder, images);
    let settings = &encoder.common.settings;
    let Settings { width, height, .. } = *settings;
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
        let Margins {
            luma,
            chroma: [cb, cr],
        } = &*expected.margins;
        let planes: [Vec<&[u8]>; 3] = [
            luma.rows().collect(),
            cb.rows().collect(),
            cr.rows().collect(),
        ];
        for (plane, expected) in planes.iter().enumerate() {
            let rows = frame.rows(plane).unwrap();
            for (y, row) in rows.enumerate() {
                assert!(
                    *row == expected[y][..row.len()],
                    "{settings:?}, frame {i}, plane {plane}, row {y}"
                );
            }
        }
    }
    packets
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
                settings.speed = (quantizer + noise as u8 / 12) % (Settings::MAX_SPEED + 1);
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
            settings.speed = (b_frames + reference_frames) % (Settings::MAX_SPEED + 1);
            check(&settings, (0..60).map(|i| picture(48, 32, i, 3)));
        }
    }
}

#[test]
fn b_frames_come_after_the_next_frame() {
    let mut settings = Settings::new(16, 16);
    settings.key_frame_interval = 7;
    settings.lookahead = 0;
    settings.b_frames = 3;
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
    for (noise, b_frames) in [(0, 0), (12, 0), (0, 3), (12, 3), (12, 7)] {
        let mut settings = Settings::new(320, 176);
        settings.b_frames = b_frames;
        settings.lookahead = 0;
        settings.speed = 0;
        let mut encoder = Encoder::new(settings).unwrap();
        encode(&mut encoder, (0..9).map(|i| picture(320, 176, i, noise)));
        for (number, origin) in &encoder.results {
            let is_b = number % (i64::from(b_frames) + 1) > 0;
            let picture = &origin.reference.view.picture;
            for mb in (0..220).map(|i| picture.macroblock(i)) {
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
    assert_eq!(encoder.common.headers.level.vectors_in_two(), 16);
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
        let origin = &encoder.results[&packet.timestamp];
        let picture = &origin.reference.view.picture;
        assert!((0..16).any(|i| picture.macroblock(i).kind == Kind::Pcm));
    }
    check(&settings, images());
}

/// This needs the right images around each one, and how everything moves between them.
#[test]
fn noise_does_not_cost_much() {
    let [with_noise, without] = [false, true].map(|denoise| {
        let mut settings = Settings::new(96, 64);
        settings.rate_control = RateControl::Quality(16.0);
        settings.denoise = denoise;
        settings.key_frame_interval = 20;
        check(&settings, (0..50).map(|i| picture(96, 64, i, 6)))
    });
    assert!(4 * without < 3 * with_noise, "{without} and {with_noise}");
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
    let sps = [&[0x67], &*encoder.common.headers.sps].concat();
    let info = StreamInfo::from_nal(&sps).unwrap();
    assert_eq!((info.width(), info.height()), (1918, 1078));
    assert_eq!(info.frame_rate(), Some((60000, 1001)));
}

fn colours(matrix_coefficients: u8) -> ColourDescription {
    ColourDescription {
        colour_primaries: 9,
        transfer_characteristics: 1,
        matrix_coefficients,
    }
}

#[test]
fn streams_tell_how_to_show_them() {
    let info = |change: &dyn Fn(&mut Settings)| {
        let mut settings = Settings::new(720, 576);
        change(&mut settings);
        StreamInfo::from_config(&Encoder::new(settings).unwrap().config()).unwrap()
    };
    let plain = info(&|_| {});
    assert_eq!(plain.sample_aspect_ratio(), None);
    assert_eq!(plain.colour_description(), None);
    assert!(!plain.is_full_range());
    for ratio in [(1, 1), (16, 11), (2, 1), (64, 45), (65535, 1)] {
        let info = info(&|settings| settings.sample_aspect_ratio = Some(ratio));
        assert_eq!(info.sample_aspect_ratio(), Some(ratio));
    }
    for is_full_range in [false, true] {
        for colours in [None, Some(colours(9))] {
            let info = info(&|settings| {
                settings.is_full_range = is_full_range;
                settings.colour_description = colours;
                settings.frame_rate = Some((25, 1));
            });
            assert_eq!(info.is_full_range(), is_full_range);
            assert_eq!(info.colour_description(), colours);
            assert_eq!(info.frame_rate(), Some((25, 1)));
        }
    }
}

const PROFILES: [Profile; 3] = [Profile::Baseline, Profile::Main, Profile::High];

#[test]
fn all_profiles_with_both_kinds_of_coding() {
    for profile in PROFILES {
        for cabac in [false, true] {
            LONGEST_PREFIX.set(0);
            for quantizer in [0, 2, 9, 20, 28, 37, 51] {
                for noise in [0, 12, 255] {
                    let mut settings = Settings::new(150, 86);
                    settings.profile = profile;
                    settings.cabac = cabac;
                    settings.rate_control = RateControl::Quantizer(quantizer);
                    settings.reference_frames = 1 + quantizer % 4;
                    settings.b_frames = quantizer % 5;
                    let images = (0..8).map(|i| picture(150, 86, i, noise));
                    check(&settings, images);
                }
            }
            // Fades, scenes, and a quantizer for each macroblock
            let mut settings = Settings::new(160, 96);
            settings.profile = profile;
            settings.cabac = cabac;
            let images = |i: usize| faded(picture(160, 96, i, 2), 64 - 4 * i);
            check(&settings, (0..12).map(images).chain(scenes(8, 24)));
            // Still pictures end with a run of skipped macroblocks.
            settings.rate_control = RateControl::Quantizer(30);
            check(&settings, (0..4).map(|_| picture(160, 96, 0, 0)));
            if profile != Profile::High {
                assert!(LONGEST_PREFIX.get() <= 15);
            }
        }
    }
}

#[test]
fn levels_that_are_too_large_for_simple_profiles() {
    for profile in PROFILES {
        let mut settings = Settings::new(64, 64);
        settings.profile = profile;
        settings.cabac = false;
        settings.rate_control = RateControl::Quantizer(0);
        LONGEST_PREFIX.set(0);
        // A checkerboard in Cb and Cr. Each macroblock is the opposite of those that it
        // is predicted from, and a DC level stands for all of it.
        let images = (0..4).map(|i| {
            let mut image = vec![128; 64 * 64 * 3 / 2];
            for (at, sample) in image[64 * 64..].iter_mut().enumerate() {
                let (x, y) = (at % 32 / 8, at / 32 / 8);
                *sample = if (x + y + i) % 2 == 0 { 255 } else { 0 };
            }
            image
        });
        check(&settings, images);
        let longest = LONGEST_PREFIX.get();
        assert_eq!(longest > 15, profile == Profile::High, "{longest}");
    }
}

#[test]
fn simple_profiles_only_have_simple_tools() {
    for (profile, cabac) in [
        (Profile::Baseline, true),
        (Profile::Main, true),
        (Profile::Main, false),
        (Profile::High, false),
    ] {
        let mut settings = Settings::new(64, 48);
        settings.profile = profile;
        settings.cabac = cabac;
        let mut encoder = Encoder::new(settings).unwrap();
        let is_baseline = profile == Profile::Baseline;
        let pps = &encoder.common.pps;
        assert_eq!(pps.entropy_coding_mode_flag, cabac && !is_baseline);
        assert_eq!(pps.weighted_pred_flag, !is_baseline);
        assert_eq!(pps.weighted_bipred_idc, if is_baseline { 0 } else { 2 });
        assert_eq!(pps.transform_8x8_mode_flag, profile == Profile::High);
        let idc = [66, 77, 100][profile as usize];
        assert_eq!(encoder.common.sps.profile_idc, idc);
        assert_eq!(encoder.config()[1], idc);
        let packets = encode(&mut encoder, (0..6).map(|i| picture(64, 48, i, 3)));
        let has_b_frames = packets.iter().any(|packet| packet.is_discardable);
        assert_eq!(has_b_frames, !is_baseline);
    }
}

#[test]
fn files_get_what_they_need() {
    let images = || (0..30).map(|i| picture(64, 48, i, 3));
    for profile in PROFILES {
        let [with_lengths, with_codes] =
            [StreamFormat::Lengths, StreamFormat::StartCodes].map(|stream_format| {
                let mut settings = Settings::new(64, 48);
                settings.profile = profile;
                settings.stream_format = stream_format;
                settings.key_frame_interval = 12;
                let mut encoder = Encoder::new(settings).unwrap();
                (encoder.config(), encode(&mut encoder, images()))
            });
        assert_eq!(with_lengths.0, with_codes.0);
        let mut decoder = Decoder::new();
        decoder.configure(&with_lengths.0).unwrap();
        let mut frames = Vec::new();
        for (packet, other) in with_lengths.1.iter().zip(&with_codes.1) {
            // Only the parameter sets are missing.
            let unit = annex_b_units(&other.data).last().unwrap();
            assert_eq!(packet.data[..4], (unit.len() as u32).to_be_bytes());
            assert_eq!(&packet.data[4..], unit);
            assert_eq!(packet.decoding_timestamp, other.decoding_timestamp);
            let timestamp = Some(packet.timestamp);
            decoder.decode_sample(&packet.data, timestamp).unwrap();
            frames.extend(std::iter::from_fn(|| decoder.next_frame()));
        }
        decoder.flush();
        frames.extend(std::iter::from_fn(|| decoder.next_frame()));
        let timestamps: Vec<_> = frames.iter().filter_map(Frame::timestamp).collect();
        assert_eq!(timestamps, (0..30).collect::<Vec<i64>>());
        let keys = with_codes.1.iter().filter(|packet| packet.is_key_frame);
        for key in keys {
            let units = annex_b_units(&key.data).map(|unit| unit[0] & 31);
            assert_eq!(units.collect::<Vec<_>>(), [7, 8, 5]);
        }
    }
}

#[test]
fn decoding_times_always_increase() {
    for b_frames in [0, 1, 2, 3, 7, 16] {
        for lookahead in [0, 20] {
            // How many images there are between flushes.
            for counts in [&[40][..], &[1, 2, 3, 30, 1, 1], &[2, 1, 9], &[1]] {
                let mut settings = Settings::new(16, 16);
                settings.b_frames = b_frames;
                settings.lookahead = lookahead;
                settings.key_frame_interval = 25;
                let mut encoder = Encoder::new(settings).unwrap();
                let mut number = 0;
                // Frames that last longer and longer.
                let time = |number: i64| 1000 + number * 40 + number * number;
                for &count in counts {
                    for _ in 0..count {
                        let image = picture(16, 16, number as usize, 0);
                        let image = Image::from_i420(&image, 16, 16).unwrap();
                        encoder.encode(&image, time(number)).unwrap();
                        number += 1;
                    }
                    encoder.flush();
                }
                let packets = packets(&mut encoder);
                assert_eq!(packets.len(), number as usize);
                let mut last = i64::MIN;
                for packet in &packets {
                    assert!(last < packet.decoding_timestamp);
                    assert!(packet.decoding_timestamp <= packet.timestamp);
                    last = packet.decoding_timestamp;
                }
                if b_frames == 0 {
                    let is_same = |packet: &Packet| packet.timestamp == packet.decoding_timestamp;
                    assert!(packets.iter().all(is_same));
                }
            }
        }
    }
    // Images without times, or with the strangest ones, do no harm.
    for times in [[0; 3], [i64::MIN, i64::MAX, 0], [i64::MAX, i64::MIN, 7]] {
        let mut encoder = Encoder::new(Settings::new(16, 16)).unwrap();
        for time in times {
            let image = picture(16, 16, 0, 0);
            let image = Image::from_i420(&image, 16, 16).unwrap();
            encoder.encode(&image, time).unwrap();
        }
        encoder.flush();
        assert_eq!(packets(&mut encoder).len(), 3);
    }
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
        (|s| s.threads = 0, "threads"),
        (|s| s.key_frame_interval = 0, "key_frame_interval"),
        (|s| s.reference_frames = 0, "reference_frames"),
        (|s| s.reference_frames = 17, "reference_frames"),
        (|s| s.b_frames = 17, "b_frames"),
        (|s| s.speed = Settings::MAX_SPEED + 1, "speed"),
        (
            |s| s.sample_aspect_ratio = Some((1, 0)),
            "sample_aspect_ratio",
        ),
        (
            |s| s.colour_description = Some(colours(0)),
            "colour_description",
        ),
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

#[test]
fn fast_motion_of_everything_is_found() {
    let (width, height) = (320, 176);
    // Squares of random brightness.
    let sample = |x: usize, y: usize| {
        let random = (x / 9 * 1_664_525 + y / 7 * 91).wrapping_mul(1_013_904_223) >> 7;
        random as u8 / 2 + 60
    };
    for (x, y) in [(50, 0), (0, 30), (44, 20)] {
        let size = |frames: usize| {
            let images = (0..frames).map(|i| {
                let luma = (0..width * height).map(|at| {
                    let (column, row) = (at % width, at / width);
                    sample(column + i * x, row + i * y)
                });
                luma.chain(std::iter::repeat_n(128, width * height / 2))
                    .collect()
            });
            check(&Settings::new(width, height), images)
        };
        let (one, all) = (size(1), size(9));
        // A part of each image is new.
        assert!(all < 3 * one, "{x}, {y}: {all} and {one} bytes");
    }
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
    // With several threads, one group of pictures is planned in advance, and others are still at
    // work: 3 and 8 more.
    for (threads, wait) in [(1, 9), (3, 9 + 4 + 11)] {
        let mut settings = Settings::new(16, 16);
        settings.lookahead = 9;
        settings.b_frames = 3;
        settings.threads = threads;
        let mut encoder = Encoder::new(settings).unwrap();
        for number in 0..=wait {
            assert_eq!(encoder.next_packet(), None);
            let image = picture(16, 16, number, 0);
            let image = Image::from_i420(&image, 16, 16).unwrap();
            encoder.encode(&image, number as i64).unwrap();
        }
        let first = packets(&mut encoder).len();
        assert!((1..=4).contains(&first), "{threads} and {first}");
        encoder.flush();
        assert_eq!(packets(&mut encoder).len(), wait + 1 - first);
        // Nothing is left that could come twice.
        encoder.flush();
        assert_eq!(packets(&mut encoder).len(), 0);
    }
}

#[test]
fn the_number_of_threads_changes_nothing() {
    /// The bit rate for which there are two passes.
    const TWICE: u32 = 400_000;
    let check = |(width, height): (usize, usize), change: &dyn Fn(&mut Settings)| {
        let mut settings = Settings::new(width, height);
        settings.frame_rate = Some((25, 1));
        change(&mut settings);
        let images = || {
            let moving = (0..11).map(|i| picture(width, height, i, 9));
            let noise = (0..3).map(|i| picture(width, height, i, 255));
            moving
                .chain(noise)
                .chain((0..9).map(|_| picture(width, height, 3, 0)))
        };
        let results = [1, 2, 3, 16].map(|threads| {
            settings.threads = threads;
            let encoder = match settings.rate_control {
                RateControl::Bitrate(TWICE) => {
                    let analysis = first_pass(&settings, images());
                    Encoder::with_analysis(settings.clone(), &analysis)
                }
                _ => Encoder::new(settings.clone()),
            };
            encode(&mut encoder.unwrap(), images())
        });
        assert_eq!(results[0].len(), 23);
        for result in &results[1..] {
            assert!(*result == results[0], "{settings:?}");
        }
    };
    let changes: [&dyn Fn(&mut Settings); 11] = [
        &|_| {},
        &|s| s.speed = 0,
        &|s| s.speed = Settings::MAX_SPEED,
        &|s| s.cabac = false,
        &|s| s.profile = Profile::Baseline,
        &|s| s.b_frames = 16,
        &|s| (s.b_frames, s.lookahead) = (0, 3),
        &|s| s.lookahead = 0,
        &|s| s.rate_control = RateControl::Quantizer(0),
        &|s| {
            s.rate_control = RateControl::Bitrate(900_000);
            s.max_bitrate = Some(limit(1_000_000, 500_000));
        },
        &|s| s.rate_control = RateControl::Bitrate(TWICE),
    ];
    for change in changes {
        check((150, 86), change);
    }
    // A single column or row has nothing to do for other threads.
    for size in [(2, 2), (16, 150), (150, 16), (32, 32)] {
        check(size, &|_| {});
    }
}

/// A failure would be a bug, but it must not make others wait forever.
#[test]
fn no_thread_waits_for_one_that_failed() {
    for threads in [1, 2, 4] {
        for number in 0..10 {
            let mut settings = Settings::new(64, 160);
            settings.threads = threads;
            settings.lookahead = 0;
            let mut encoder = Encoder::new(settings).unwrap();
            // Only some of the macroblocks need one of the others.
            let common = Arc::get_mut(&mut encoder.common).unwrap();
            common.quantizers.truncate(20);
            let images = [picture(64, 160, number, 10)];
            let result = || encode(&mut encoder, images.into_iter());
            assert!(panic::catch_unwind(AssertUnwindSafe(result)).is_err());
        }
    }
}

#[test]
fn encoders_can_go_away_at_any_time() {
    fn is_send<T: Send>(value: T) -> T {
        value
    }
    for count in [0, 1, 7, 30] {
        let mut settings = Settings::new(150, 86);
        settings.lookahead = 10;
        settings.threads = 4;
        let mut encoder = is_send(Encoder::new(settings).unwrap());
        for number in 0..count {
            let image = picture(150, 86, number, 5);
            let image = Image::from_i420(&image, 150, 86).unwrap();
            encoder.encode(&image, 0).unwrap();
        }
    }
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
    for rate_control in [RateControl::Quality(10.0), RateControl::Bitrate(250_000)] {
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

fn first_pass(settings: &Settings, images: impl Iterator<Item = Vec<u8>>) -> Analysis {
    let mut pass = FirstPass::new(settings.clone()).unwrap();
    for image in images {
        let image = Image::from_i420(&image, settings.width, settings.height).unwrap();
        pass.add(&image).unwrap();
    }
    pass.finish()
}

fn with_bit_rate(bits_per_second: u32) -> Settings {
    let mut settings = Settings::new(160, 96);
    settings.frame_rate = Some((25, 1));
    settings.rate_control = RateControl::Bitrate(bits_per_second);
    settings
}

/// Simple scenes and complex ones in turns. Without noise, the patterns would need far less
/// than the first pass finds, which does not divide macroblocks.
fn mixed_scenes() -> impl Iterator<Item = Vec<u8>> {
    let simple = (0..50).map(|i| picture(160, 96, i / 10, 1));
    let complex = (0..40).map(|i| picture(160, 96, i, 3));
    simple.chain(scenes(20, 60)).chain(complex)
}

#[test]
fn two_passes_reach_a_bit_rate() {
    for bits_per_second in [40_000, 150_000, 1_000_000] {
        for lookahead in [0, 20] {
            let mut settings = with_bit_rate(bits_per_second);
            settings.lookahead = lookahead;
            let analysis = first_pass(&settings, mixed_scenes());
            assert_eq!(analysis.frames(), 150);
            let encoder = Encoder::with_analysis(settings, &analysis).unwrap();
            let packets = checked(encoder, mixed_scenes());
            let bits: usize = packets.iter().map(|packet| packet.data.len() * 8).sum();
            let wanted = bits_per_second as usize * 6;
            // Real videos come much closer.
            assert!(
                bits.abs_diff(wanted) < wanted / 5,
                "{lookahead}: {bits} instead of {wanted} bits"
            );
        }
    }
}

#[test]
fn two_passes_keep_to_the_buffer() {
    let mut settings = with_bit_rate(300_000);
    let max = limit(400_000, 300_000);
    settings.max_bitrate = Some(max);
    let analysis = first_pass(&settings, mixed_scenes());
    let encoder = Encoder::with_analysis(settings, &analysis).unwrap();
    let mut fill = 0.9 * f64::from(max.buffer);
    let mut bits = 0;
    for packet in checked(encoder, mixed_scenes()) {
        bits += packet.data.len() * 8;
        fill -= 8.0 * packet.data.len() as f64;
        assert!(fill >= 0.0, "at {}", packet.timestamp);
        fill = (fill + f64::from(max.bits_per_second) / 25.0).min(max.buffer.into());
    }
    // As above, real videos come much closer.
    assert!(bits.abs_diff(1_800_000) < 300_000, "{bits} bits");
}

#[test]
fn other_settings_in_the_second_pass() {
    let settings = with_bit_rate(200_000);
    let analysis = first_pass(&settings, mixed_scenes());
    let error = |change: &dyn Fn(&mut Settings)| {
        let mut settings = settings.clone();
        change(&mut settings);
        Encoder::with_analysis(settings, &analysis).err()
    };
    for change in [
        (|s| s.width = 162) as fn(&mut Settings),
        (|s| s.lookahead = 39),
        (|s| s.b_frames = 2),
        (|s| s.key_frame_interval = 249),
    ] {
        assert_eq!(error(&change), Some(EncodeError::OtherVideo));
    }
    let constant = RateControl::Quality(20.0);
    let expected = Some(EncodeError::InvalidSetting("rate_control"));
    assert_eq!(error(&|s| s.rate_control = constant), expected);
    let mut wrong = settings.clone();
    wrong.rate_control = constant;
    assert_eq!(FirstPass::new(wrong).err(), expected);
    // These may differ.
    let mut settings = settings;
    settings.rate_control = RateControl::Bitrate(400_000);
    settings.profile = Profile::Main;
    settings.reference_frames = 1;
    settings.speed = 0;
    let encoder = || Encoder::with_analysis(settings.clone(), &analysis).unwrap();
    let packets = checked(encoder(), mixed_scenes());
    // The frames still have the same roles.
    let roles = analysis.roles();
    for packet in &packets {
        let role = roles[packet.timestamp as usize];
        assert_eq!(packet.is_key_frame, role == Role::Key);
        assert_eq!(packet.is_discardable, role == Role::B);
    }
    let bits: usize = packets.iter().map(|packet| packet.data.len() * 8).sum();
    assert!(bits.abs_diff(2_400_000) < 600_000, "{bits} bits");

    // Another video, and a flush where the first pass had none, do no harm.
    let mut other = encoder();
    encode(&mut other, scenes(9, 70));
    encode(&mut other, scenes(3, 80));
    // But it must not be longer.
    let image = picture(160, 96, 0, 0);
    let image = Image::from_i420(&image, 160, 96).unwrap();
    assert_eq!(other.encode(&image, 0), Err(EncodeError::OtherVideo));
    let nothing = first_pass(&settings, std::iter::empty());
    let mut encoder = Encoder::with_analysis(settings, &nothing).unwrap();
    encoder.flush();
    assert_eq!(encoder.encode(&image, 0), Err(EncodeError::OtherVideo));
}

/// Which groups of pictures there are depends on the speed, but the first pass is as quick as
/// possible in all other ways.
#[test]
fn the_first_pass_plans_like_the_second() {
    let roles = [2, 5].map(|speed| {
        let mut settings = with_bit_rate(200_000);
        settings.speed = speed;
        let roles = first_pass(&settings, mixed_scenes()).roles();
        let mut alone = Encoder::new(settings).unwrap();
        for packet in encode(&mut alone, mixed_scenes()) {
            let role = roles[packet.timestamp as usize];
            assert_eq!(packet.is_key_frame, role == Role::Key);
            assert_eq!(packet.is_discardable, role == Role::B);
        }
        roles
    });
    assert_ne!(roles[0], roles[1]);
}

#[test]
fn an_analysis_can_be_stored() {
    let settings = with_bit_rate(200_000);
    let analysis = first_pass(&settings, mixed_scenes().take(30));
    let text = analysis.to_string();
    assert_eq!(text.parse(), Ok(analysis));
    assert_eq!(
        text.replace('\n', "\r\n")
            .parse::<Analysis>()
            .unwrap()
            .frames(),
        30
    );
    let lines: Vec<_> = text.lines().collect();
    for missing in 0..lines.len() {
        let mut lines = lines.clone();
        lines.remove(missing);
        let result = lines.join("\n").parse::<Analysis>();
        assert_eq!(result, Err(EncodeError::InvalidAnalysis), "{missing}");
    }
    let changed = |from: &str, to: &str| text.replacen(from, to, 1).parse::<Analysis>();
    for (from, to) in [
        ("pass 1", "pass 2"),
        ("key 0 ", "key 1 "),
        ("key 0 ", "key 30 "),
        ("key 0 ", "key -1 "),
        ("key 0 ", "key 0 NaN "),
        ("key 0 ", "key 0 52 "),
        ("key", "i"),
        ("size 160", "size"),
    ] {
        assert!(changed(from, to).is_err(), "{from} {to}");
    }
}
