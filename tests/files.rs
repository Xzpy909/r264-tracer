//! Reads video from MP4 and MKV files.

mod common;

use std::fs::{self, File};
use std::io::Cursor;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

use r264_tracer::container::{Error, VideoFile};
use r264_tracer::{Decoder, Frame};

const FILES: [(&str, &[u8]); 4] = [
    ("clip.mp4", include_bytes!("data/clip.mp4")),
    // Fragmented.
    (
        "clip-fragments.mp4",
        include_bytes!("data/clip-fragments.mp4"),
    ),
    ("clip.mkv", include_bytes!("data/clip.mkv")),
    // Clusters of unknown size, and no cues.
    ("clip-live.mkv", include_bytes!("data/clip-live.mkv")),
];

/// The stream that is in the files. It has 5 frames per second and a key frame
/// every 6 frames.
const STREAM: &[u8] = include_bytes!("data/clip.h264");
const FRAME_TIME: i64 = 200_000_000;

/// Decodes the rest of a file, going on after errors.
fn decode_rest<R: std::io::Read + std::io::Seek>(
    file: &mut VideoFile<R>,
    decoder: &mut Decoder,
) -> (Vec<Frame>, usize) {
    let mut frames = Vec::new();
    let mut errors = 0;
    loop {
        match file.next_packet() {
            Ok(Some(packet)) => errors += usize::from(decoder.decode_packet(&packet).is_err()),
            Ok(None) => break,
            Err(Error::Io(error)) => panic!("{error}"),
            Err(_) => errors += 1,
        }
        frames.extend(std::iter::from_fn(|| decoder.next_frame()));
    }
    decoder.flush();
    frames.extend(std::iter::from_fn(|| decoder.next_frame()));
    (frames, errors)
}

fn samples(frames: &[Frame]) -> Vec<Vec<u8>> {
    frames.iter().map(common::raw).collect()
}

fn times(frames: &[Frame]) -> Vec<i64> {
    frames.iter().map(|f| f.timestamp().unwrap()).collect()
}

#[test]
fn files_have_the_frames_of_the_stream() {
    let expected = samples(&common::decode(STREAM));
    for (name, data) in FILES {
        let mut file = VideoFile::open(Cursor::new(data)).unwrap();
        for threads in [0, 2] {
            let mut decoder = Decoder::with_threads(threads);
            let (frames, errors) = decode_rest(&mut file, &mut decoder);
            assert_eq!(errors, 0, "{name}");
            assert!(samples(&frames) == expected, "{name}");
            let numbers = 0..expected.len() as i64;
            assert!(
                times(&frames)
                    .into_iter()
                    .eq(numbers.map(|n| n * FRAME_TIME)),
                "{name}"
            );
            file.seek(Duration::ZERO).unwrap();
        }
        if name != "clip-live.mkv" {
            assert_eq!(file.duration(), Some(Duration::from_millis(3600)), "{name}");
        }
    }
}

#[test]
fn seeking_finds_the_key_frame_before() {
    let expected = samples(&common::decode(STREAM));
    for (name, data) in FILES {
        let mut file = VideoFile::open(Cursor::new(data)).unwrap();
        let mut decoder = Decoder::new();
        // From the middle, and in any order.
        file.next_packet().unwrap();
        for (milliseconds, first) in [(1300, 6), (0, 0), (2399, 6), (2400, 12), (99_999, 12)] {
            file.seek(Duration::from_millis(milliseconds)).unwrap();
            decoder.reset();
            let (frames, errors) = decode_rest(&mut file, &mut decoder);
            assert_eq!(errors, 0, "{name}");
            assert_eq!(times(&frames)[0], first as i64 * FRAME_TIME, "{name}");
            assert!(samples(&frames) == expected[first..], "{name}");
        }
    }
}

#[test]
fn files_can_be_cut_off_anywhere() {
    for (name, data) in FILES {
        let mut most = 0;
        for end in (0..data.len()).step_by(97) {
            if let Ok(mut file) = VideoFile::open(Cursor::new(&data[..end])) {
                let (frames, _) = decode_rest(&mut file, &mut Decoder::new());
                most = most.max(frames.len());
            }
        }
        // The header of an ordinary MP4 file is at its end.
        assert!(most > 10 || name == "clip.mp4", "{name}");
    }
}

/// Runs FFmpeg or one of its tools and returns the output.
fn run(program: &str, arguments: &[&str]) -> Vec<u8> {
    let output = Command::new(program).args(arguments).output();
    let output = output.expect("ffmpeg should be installed");
    let messages = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{arguments:?}: {messages}");
    output.stdout
}

/// Containers and the options to write them with.
const OPTIONS: [(&str, &str); 16] = [
    ("mp4", ""),
    ("mp4", "-movflags faststart"),
    ("mp4", "-movflags negative_cts_offsets"),
    ("mp4", "-use_editlist 0"),
    ("mp4", "-output_ts_offset 1.5"),
    ("mp4", "-video_track_timescale 90000"),
    ("mp4", "-movflags frag_keyframe+empty_moov"),
    (
        "mp4",
        "-movflags frag_every_frame+empty_moov+default_base_moof",
    ),
    ("mp4", "-movflags frag_keyframe+empty_moov+omit_tfhd_offset"),
    ("mp4", "-movflags frag_keyframe+separate_moof+delay_moov"),
    ("mp4", "-movflags frag_keyframe"),
    ("mov", ""),
    ("matroska", ""),
    ("matroska", "-live 1"),
    ("matroska", "-reserve_index_space 10000"),
    ("matroska", "-cluster_time_limit 300 -output_ts_offset 1.5"),
];

#[test]
#[ignore = "needs ffmpeg with libx264"]
fn matches_ffmpeg() {
    let dir = std::env::temp_dir().join(format!("r264-files-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    for (rate, codec) in [
        (
            "30000/1001",
            "keyint=9:bframes=3:b-adapt=0:b-pyramid=normal",
        ),
        ("24", "keyint=20:bframes=0:ref=3"),
        ("50", "keyint=12:open-gop=1:bframes=2:b-adapt=0"),
    ] {
        let source = format!("testsrc2=size=150x86:rate={rate}");
        for (format, options) in OPTIONS {
            for audio in [true, false] {
                let path = dir.join("clip");
                let path = path.to_str().unwrap();
                let mut arguments = vec!["-v", "error", "-y", "-f", "lavfi", "-i", &source];
                if audio {
                    arguments.extend(["-f", "lavfi", "-i", "sine", "-map", "1", "-map", "0"]);
                    arguments.extend(["-c:a", "aac"]);
                }
                arguments.extend(["-t", "2", "-pix_fmt", "yuv420p", "-c:v", "libx264"]);
                arguments.extend(["-x264-params", codec]);
                arguments.extend(options.split_whitespace());
                arguments.extend(["-f", format, path]);
                run("ffmpeg", &arguments);
                compare(
                    Path::new(path),
                    &format!("{codec} {format} {options} {audio}"),
                );
            }
        }
    }
    fs::remove_dir_all(&dir).unwrap();
}

fn compare(path: &Path, case: &str) {
    let name = path.to_str().unwrap();
    let mut file = VideoFile::open(File::open(path).unwrap()).unwrap();
    let (frames, errors) = decode_rest(&mut file, &mut Decoder::new());
    assert_eq!(errors, 0, "{case}");

    let selected = ["-v", "error", "-select_streams", "v", "-of", "csv=p=0"];
    let entries = ["-show_entries", "frame=pts_time", name];
    let expected = String::from_utf8(run("ffprobe", &[&selected[..], &entries].concat())).unwrap();
    let expected: Vec<f64> = expected
        .lines()
        .map(|line| line.trim_end_matches(',').parse().unwrap())
        .collect();
    // FFmpeg leaves out what comes before the start.
    let shown: Vec<_> = times(&frames).into_iter().filter(|&t| t >= 0).collect();
    let is_same = |(ours, expected): (&i64, &f64)| (*ours as f64 / 1e9 - expected).abs() < 2e-6;
    assert_eq!(shown.len(), expected.len(), "{case}");
    assert!(
        shown.iter().zip(&expected).all(is_same),
        "{case}: {shown:?} instead of {expected:?}"
    );

    let output = ["-fps_mode", "passthrough", "-f", "rawvideo", "-"];
    let arguments = [&["-v", "error", "-i", name][..], &output].concat();
    let ours: Vec<u8> = samples(&frames).concat();
    assert!(ours == run("ffmpeg", &arguments), "{case}");

    // Seeking to each frame gives that frame.
    let mut decoder = Decoder::new();
    for (i, frame) in frames.iter().enumerate().step_by(7) {
        let time = frame.timestamp().unwrap();
        file.seek(Duration::from_nanos(time as u64)).unwrap();
        decoder.reset();
        let rest = decode_rest(&mut file, &mut decoder).0;
        let rest: Vec<_> = rest
            .into_iter()
            .filter(|f| f.timestamp() >= Some(time))
            .collect();
        assert!(rest == frames[i..], "{case}: seeking to frame {i}");
    }
}
