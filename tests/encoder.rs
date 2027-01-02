//! Encodes videos that FFmpeg makes and compares what FFmpeg decodes from the
//! streams with what our decoder gets. That this is also what the encoder means is
//! checked in `src/encoder/tests.rs`. Needs `ffmpeg`, so it only runs on request:
//!
//! ```sh
//! cargo test --release --features unstable-encoder --test encoder -- --ignored
//! ```

mod common;

use std::path::Path;
use std::process::Command;

use common::{decode, raw};
use r264_tracer::encoder::{Encoder, Image, Profile, RateControl, Settings};

/// Size, and a source for FFmpeg.
const SOURCES: [((usize, usize), &str); 6] = [
    ((176, 144), "testsrc2=size=176x144"),
    ((208, 112), "mandelbrot=size=208x112:start_scale=0.5"),
    ((150, 86), "testsrc2=size=150x86,noise=alls=40:allf=t"),
    // Fast motion, also from outside the picture.
    (
        (192, 160),
        "testsrc2=size=640x480,crop=192:160:'mod(n*37,448)':'mod(n*23,320)'",
    ),
    // A fade to black and back.
    (
        (160, 128),
        "testsrc2=size=160x128,fade=out:0:10,fade=in:10:10",
    ),
    // For large levels and I_PCM.
    ((64, 48), "color=gray:size=64x48,noise=alls=100:allf=t"),
];

const QUANTIZERS: [u8; 11] = [0, 3, 6, 10, 14, 19, 24, 29, 35, 42, 51];

const FRAMES: usize = 20;

fn ffmpeg(args: &[&str], path: &Path) -> Vec<u8> {
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-xerror"])
        .args(args)
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-"])
        .current_dir(path)
        .output()
        .expect("ffmpeg runs");
    let messages = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success() && messages.is_empty(), "{messages}");
    output.stdout
}

#[test]
#[ignore = "needs ffmpeg"]
fn ffmpeg_decodes_the_same() {
    let dir = std::env::temp_dir().join(format!("r264-encoder-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for ((width, height), source) in SOURCES {
        let frames = FRAMES.to_string();
        let video = ffmpeg(&["-f", "lavfi", "-i", source, "-frames:v", &frames], &dir);
        let size = width * height * 3 / 2;
        assert_eq!(video.len(), FRAMES * size);
        for (i, quantizer) in QUANTIZERS.into_iter().enumerate() {
            let mut settings = Settings::new(width, height);
            // All the same in every third stream.
            settings.rate_control = match quantizer % 3 {
                0 => RateControl::Quantizer(quantizer),
                _ => RateControl::Quality(quantizer.into()),
            };
            settings.lookahead = quantizer.into();
            settings.key_frame_interval = 14;
            // All of them, and in another order for each source.
            settings.speed = ((i + height / 16) % (usize::from(Settings::MAX_SPEED) + 1)) as u8;
            settings.threads = 1 + i % 4;
            // 0 to 7, and different ones for each source.
            settings.b_frames = ((usize::from(quantizer) + width / 16) % 8) as u8;
            // Each source has all of these.
            (settings.profile, settings.cabac) = match quantizer % 5 {
                0 => (Profile::Baseline, false),
                1 => (Profile::Main, true),
                2 => (Profile::High, false),
                3 => (Profile::Main, false),
                _ => (Profile::High, true),
            };
            let mut encoder = Encoder::new(settings).unwrap();
            let mut stream = Vec::new();
            for image in video.chunks_exact(size) {
                let image = Image::from_i420(image, width, height).unwrap();
                encoder.encode(&image, 0).unwrap();
            }
            encoder.flush();
            while let Some(packet) = encoder.next_packet() {
                stream.extend(packet.data);
            }
            std::fs::write(dir.join("stream.h264"), &stream).unwrap();
            let theirs = ffmpeg(&["-i", "stream.h264", "-fps_mode", "passthrough"], &dir);
            let ours: Vec<u8> = decode(&stream).iter().flat_map(raw).collect();
            assert_eq!(ours.len(), video.len());
            assert!(ours == theirs, "{source}, quantizer {quantizer}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
