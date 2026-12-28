//! Encodes many small streams with FFmpeg and x264 and compares every frame
//! with FFmpeg's decoder. Needs `ffmpeg` with libx264, so it only runs on
//! request:
//!
//! ```sh
//! cargo test --release --test ffmpeg_sweep -- --ignored
//! ```

mod common;

use std::path::Path;
use std::process::Command;

use r264_tracer::{Scan, nal};

const SOURCES: [&str; 4] = [
    "testsrc2=size=176x144:rate=5",
    "mandelbrot=size=208x112:rate=5:start_scale=0.5",
    // Not a multiple of 16, so the frames are cropped.
    "testsrc2=size=150x88:rate=5,noise=alls=40:allf=t",
    // Noise only, for large levels and I_PCM.
    "color=gray:size=64x48:rate=5,noise=alls=100:allf=t",
];

const QPS: [u8; 9] = [1, 5, 12, 18, 24, 29, 35, 42, 51];

/// x264 options for the Baseline profile and the number of frames to encode
/// with them.
const BASELINE: [(u32, &str); 18] = [
    (3, "keyint=1"),
    (3, "keyint=1:deblock=6,6:chroma-qp-offset=-12"),
    (3, "keyint=1:deblock=-3,-2:chroma-qp-offset=12"),
    (3, "keyint=1:no-deblock=1:slices=3"),
    (3, "keyint=1:slices=4"),
    // Slices that end in the middle of a row.
    (3, "keyint=1:slice-max-mbs=7"),
    // Deblocking that stops at slice edges.
    (3, "keyint=1:sliced-threads=1:threads=3"),
    (3, "keyint=1:aq-mode=2:aq-strength=3:partitions=all"),
    (3, "keyint=1:partitions=none:constrained-intra=1"),
    // From here on with P slices.
    (8, "ref=1:partitions=none:me=dia:subme=1"),
    (8, "ref=4:partitions=all:subme=9:me=umh:trellis=0"),
    (8, "ref=3:partitions=all:subme=7:slices=3:deblock=3,3"),
    (8, "ref=2:partitions=all:slice-max-mbs=7:no-deblock=1"),
    (8, "ref=2:partitions=all:sliced-threads=1:threads=3"),
    (8, "ref=2:constrained-intra=1:partitions=all:subme=8"),
    (8, "ref=2:intra-refresh=1:keyint=5:partitions=all"),
    (8, "ref=4:keyint=4:min-keyint=1:open-gop=1:mixed-refs=1"),
    (
        8,
        "ref=2:aq-mode=2:aq-strength=3:no-dct-decimate=1:no-fast-pskip=1",
    ),
];

/// The same for the Main profile, which has CABAC and B slices.
const MAIN: [(u32, &str); 14] = [
    (3, "keyint=1:slices=2"),
    (3, "keyint=1:partitions=all:trellis=2:cabac-idc=1"),
    (8, "bframes=0:weightp=0:ref=2:cabac-idc=1"),
    (8, "bframes=0:weightp=2:ref=3:cabac-idc=2:partitions=all"),
    (8, "bframes=0:cabac=0:weightp=2:ref=3"),
    (
        8,
        "bframes=2:b-adapt=0:direct=spatial:weightb=0:partitions=all",
    ),
    (
        8,
        "bframes=2:b-adapt=0:direct=temporal:weightb=0:partitions=all",
    ),
    (
        8,
        "bframes=3:b-adapt=0:direct=spatial:weightb=1:ref=4:subme=9",
    ),
    (
        8,
        "bframes=3:b-adapt=0:direct=temporal:weightb=1:ref=4:subme=9",
    ),
    (
        8,
        "bframes=3:b-adapt=0:b-pyramid=strict:cabac=0:direct=temporal",
    ),
    (
        8,
        "bframes=3:b-adapt=0:b-pyramid=normal:direct=auto:slices=3",
    ),
    (8, "bframes=3:b-adapt=0:keyint=4:min-keyint=1:open-gop=1"),
    (8, "bframes=1:b-adapt=0:constrained-intra=1:slice-max-mbs=7"),
    (
        8,
        "bframes=2:b-adapt=0:aq-mode=2:aq-strength=3:no-dct-decimate=1:cabac-idc=2",
    ),
];

/// The same for the High profile, which has the 8x8 transform.
const HIGH: [(u32, &str); 12] = [
    (3, "keyint=1"),
    (3, "keyint=1:cabac=0:slices=3"),
    (3, "keyint=1:partitions=i8x8:cqm=jvt"),
    (
        3,
        "keyint=1:cabac=0:constrained-intra=1:cqm=jvt:partitions=all",
    ),
    (8, "bframes=0:ref=2:partitions=all:cabac=0"),
    (8, "bframes=3:b-adapt=0:ref=3:partitions=all"),
    (8, "bframes=3:b-adapt=0:ref=3:cabac=0:direct=temporal"),
    (8, "bframes=2:b-adapt=0:cqm=jvt:subme=9:direct=spatial"),
    (8, "bframes=2:b-adapt=0:cqm=jvt:cabac=0"),
    (8, "bframes=2:b-adapt=0:slice-max-mbs=7:deblock=3,3"),
    (
        8,
        "bframes=0:ref=2:constrained-intra=1:partitions=i8x8,p8x8",
    ),
    (
        8,
        "bframes=1:b-adapt=0:aq-mode=2:aq-strength=3:no-dct-decimate=1",
    ),
];

/// The same for the High 10 profile, with 10 bits per sample.
const HIGH_10: [(u32, &str); 9] = [
    (3, "keyint=1:partitions=all"),
    (3, "keyint=1:cabac=0:slices=3:chroma-qp-offset=-12"),
    (3, "keyint=1:cqm=jvt:deblock=6,6:chroma-qp-offset=12"),
    (8, "bframes=0:ref=3:partitions=all:cabac=0:weightp=2"),
    (8, "bframes=3:b-adapt=0:ref=3:partitions=all:direct=spatial"),
    (8, "bframes=3:b-adapt=0:ref=3:direct=temporal:weightb=1"),
    (8, "bframes=2:b-adapt=0:cqm=jvt:slice-max-mbs=7:deblock=3,3"),
    (8, "bframes=2:b-adapt=0:sliced-threads=1:threads=3:subme=9"),
    (
        8,
        "bframes=1:b-adapt=0:aq-mode=2:aq-strength=3:no-dct-decimate=1",
    ),
];

/// The same for 4:2:2 and 4:4:4 chroma, with 8 and with 10 bits per sample, and
/// for RGB.
const MORE_CHROMA: [(u32, &str); 12] = [
    (3, "keyint=1:partitions=all"),
    (3, "keyint=1:cabac=0:slices=3:chroma-qp-offset=-12"),
    (3, "keyint=1:constrained-intra=1:chroma-qp-offset=12"),
    (3, "keyint=1:cqm=jvt:deblock=6,6"),
    (8, "bframes=0:ref=3:partitions=all:cabac=0:weightp=2"),
    (8, "bframes=3:b-adapt=0:ref=3:partitions=all:direct=spatial"),
    (8, "bframes=3:b-adapt=0:ref=3:direct=temporal:weightb=1"),
    (8, "bframes=2:b-adapt=0:cqm=jvt:slice-max-mbs=7:deblock=3,3"),
    (8, "bframes=2:b-adapt=0:sliced-threads=1:threads=3:cabac=0"),
    (
        8,
        "bframes=1:b-adapt=0:aq-mode=2:aq-strength=3:no-dct-decimate=1",
    ),
    (8, "tff=1:bframes=2:b-adapt=0:ref=3:partitions=all"),
    (8, "bff=1:bframes=2:b-adapt=0:ref=3:cabac=0:direct=temporal"),
];

/// Interlaced video for the High profile, where x264 chooses between field and
/// frame macroblocks for each pair. With constrained intra prediction and P
/// slices, it makes streams that are not valid.
const INTERLACED: [(u32, &str); 13] = [
    (3, "keyint=1:partitions=all"),
    (3, "keyint=1:cabac=0:slices=2"),
    (3, "keyint=1:constrained-intra=1:partitions=all"),
    (3, "keyint=1:constrained-intra=1:cabac=0:cqm=jvt"),
    (8, "bframes=0:ref=3:partitions=all:subme=9"),
    (8, "bframes=0:ref=3:cabac=0:weightp=2"),
    (8, "bframes=3:b-adapt=0:ref=3:direct=spatial:partitions=all"),
    (
        8,
        "bframes=3:b-adapt=0:ref=3:direct=temporal:partitions=all",
    ),
    (
        8,
        "bframes=3:b-adapt=0:ref=4:direct=spatial:cabac=0:slices=2",
    ),
    (8, "bframes=3:b-adapt=0:ref=4:direct=temporal:cabac=0"),
    (8, "bframes=3:b-adapt=0:b-pyramid=normal:weightb=1:subme=9"),
    (
        8,
        "bframes=2:b-adapt=0:sliced-threads=1:threads=2:deblock=3,3",
    ),
    (
        8,
        "bframes=2:b-adapt=0:aq-mode=2:aq-strength=3:no-dct-decimate=1",
    ),
];

/// Lossless video, which has only one quantizer.
const LOSSLESS: [(u32, &str); 14] = [
    (3, "keyint=1:partitions=all"),
    (3, "keyint=1:partitions=none:8x8dct=0"),
    (3, "keyint=1:partitions=i8x8:cabac=0:slices=3"),
    (3, "keyint=1:partitions=i4x4:cabac=0"),
    (3, "keyint=1:constrained-intra=1:slice-max-mbs=7"),
    (8, "bframes=0:ref=3:partitions=all:cabac=0:weightp=2"),
    (8, "bframes=0:ref=2:constrained-intra=1:partitions=all"),
    (8, "bframes=3:b-adapt=0:ref=3:partitions=all:direct=spatial"),
    (8, "bframes=3:b-adapt=0:ref=3:direct=temporal:weightb=1"),
    (8, "bframes=2:b-adapt=0:sliced-threads=1:threads=3:cabac=0"),
    (3, "tff=1:keyint=1:partitions=all"),
    (3, "bff=1:keyint=1:cabac=0"),
    (8, "tff=1:bframes=2:b-adapt=0:ref=3:partitions=all"),
    (8, "bff=1:bframes=2:b-adapt=0:ref=3:cabac=0:direct=temporal"),
];

#[test]
#[ignore = "needs ffmpeg with libx264"]
fn matches_ffmpeg() {
    let dir = std::env::temp_dir().join(format!("r264-sweep-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::thread::scope(|scope| {
        for (i, source) in SOURCES.into_iter().enumerate() {
            let path = dir.join(format!("{i}.h264"));
            scope.spawn(move || {
                for (frames, options) in LOSSLESS {
                    for format in ["", "-10", "-422", "-422-10", "-444", "-444-10", "-rgb"] {
                        let profile = format!("lossless{format}");
                        compare(source, frames, 0, &profile, options, &path);
                    }
                }
                for qp in QPS {
                    for (frames, options) in BASELINE {
                        compare(source, frames, qp, "baseline", options, &path);
                    }
                    for (frames, options) in MAIN {
                        compare(source, frames, qp, "main", options, &path);
                    }
                    for (frames, options) in HIGH {
                        compare(source, frames, qp, "high", options, &path);
                    }
                    for (frames, options) in HIGH_10 {
                        if qp < 9 && options.contains("cqm") {
                            // x264 does not allow it.
                            continue;
                        }
                        compare(source, frames, qp, "high10", options, &path);
                    }
                    for (frames, options) in MORE_CHROMA {
                        for profile in ["high422", "high444", "rgb"] {
                            compare(source, frames, qp, profile, options, &path);
                        }
                        if qp >= 9 || !options.contains("cqm") {
                            for profile in ["high422-10", "high444-10"] {
                                compare(source, frames, qp, profile, options, &path);
                            }
                        }
                    }
                    let source = format!("{source},tinterlace=interleave_top");
                    for (frames, options) in INTERLACED {
                        for order in ["tff", "bff"] {
                            let options = format!("{order}=1:{options}");
                            compare(&source, frames, qp, "high", &options, &path);
                        }
                    }
                }
            });
        }
    });
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Encodes some frames and compares both decoders' output.
fn compare(source: &str, frames: u32, qp: u8, profile: &str, options: &str, path: &Path) {
    let case = format!("{source} qp={qp} {profile} {options}");
    let (profile, format) = match profile {
        "high10" => (profile, "yuv420p10le"),
        "high422" => (profile, "yuv422p"),
        "high422-10" => ("high422", "yuv422p10le"),
        "high444" => (profile, "yuv444p"),
        "high444-10" => ("high444", "yuv444p10le"),
        "rgb" | "lossless-rgb" => ("high444", "gbrp"),
        "lossless" => ("high444", "yuv420p"),
        "lossless-10" => ("high444", "yuv420p10le"),
        "lossless-422" => ("high444", "yuv422p"),
        "lossless-422-10" => ("high444", "yuv422p10le"),
        "lossless-444" => ("high444", "yuv444p"),
        "lossless-444-10" => ("high444", "yuv444p10le"),
        _ => (profile, "yuv420p"),
    };
    // The encoder for RGB takes the samples in another order.
    let (encoder, input) = match format {
        "gbrp" => ("libx264rgb", "rgb24"),
        _ => ("libx264", format),
    };
    let status = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-f", "lavfi", "-i", source])
        .args([
            "-frames:v",
            &frames.to_string(),
            "-pix_fmt",
            input,
            "-c:v",
            encoder,
        ])
        .args(["-profile:v", profile, "-qp", &qp.to_string()])
        .args(["-x264-params", options, "-f", "h264"])
        .arg(path)
        .status()
        .expect("ffmpeg should be installed");
    assert!(status.success(), "{case}");
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-f", "rawvideo", "-pix_fmt", format, "-"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{case}");

    let decoded = common::decode(&std::fs::read(path).unwrap());
    let ours: Vec<u8> = decoded.iter().flat_map(common::raw).collect();
    assert_eq!(decoded.len(), frames as usize, "{case}");
    assert_eq!(decoded[0].is_rgb(), format == "gbrp", "{case}");
    if let Some(at) = ours.iter().zip(&output.stdout).position(|(a, b)| a != b) {
        panic!("{case}: first difference at byte {at}");
    }
    assert_eq!(ours.len(), output.stdout.len(), "{case}");
}

/// What a frame says about how to show it.
#[derive(Debug, PartialEq)]
struct Shown {
    scan: Scan,
    sample_aspect_ratio: (u16, u16),
    is_full_range: bool,
    /// Primaries, transfer and matrix.
    colours: [u8; 3],
}

#[test]
#[ignore = "needs ffmpeg with libx264"]
fn display_information_matches_ffmpeg() {
    let path = std::env::temp_dir().join(format!("r264-display-{}.h264", std::process::id()));
    let mut random = 1u32;
    let mut random = |n: u32| {
        random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (random >> 16) % n
    };
    let colours = "colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:fullrange=on";
    let old_colours = "colorprim=smpte170m:transfer=smpte170m:colormatrix=smpte170m";
    let limit = "nal-hrd=vbr:vbv-maxrate=500:vbv-bufsize=500";
    for (ratio, options, changes_timing) in [
        ("1", "bframes=1", false),
        ("40/33", colours, false),
        ("7/5", &format!("tff=1:{old_colours}"), false),
        ("16/11", &format!("bff=1:{limit}"), false),
        ("0", "fake-interlaced=1:bframes=2", false),
        ("1", &format!("pic-struct=1:{limit}"), false),
        ("1", "pic-struct=1:bframes=2:b-adapt=0", true),
        ("1", "fake-interlaced=1:pic-struct=1:bframes=0", true),
        ("1", "tff=1:bframes=2:b-adapt=0", true),
        ("1", "bff=1:bframes=0", true),
    ] {
        // Without this, FFmpeg tells x264 that the bottom field comes first.
        let field = if options.contains("tff=1") {
            "tff"
        } else {
            "bff"
        };
        let source = format!("testsrc2=size=96x64:rate=25,setsar={ratio},setfield={field}");
        let status = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "lavfi", "-i"])
            .arg(source)
            .args(["-frames:v", "60"])
            .args(["-pix_fmt", "yuv420p", "-c:v", "libx264", "-b:v", "300k"])
            .args(["-x264-params", options, "-f", "h264"])
            .arg(&path)
            .status()
            .expect("ffmpeg should be installed");
        assert!(status.success(), "{options}");
        let mut stream = std::fs::read(&path).unwrap();
        if changes_timing {
            let is_fields = options.contains("ff=1");
            let mut changed = Vec::new();
            for unit in nal::annex_b_units(&stream) {
                changed.extend([0, 0, 0, 1]);
                // x264 puts each message into a NAL unit of its own.
                if unit.starts_with(&[6, 1]) {
                    changed.extend(picture_timing(options, is_fields, &mut random));
                } else {
                    changed.extend(unit);
                }
            }
            std::fs::write(&path, &changed).unwrap();
            stream = changed;
        }
        let expected = ffmpeg_shows(&path);
        let ours: Vec<_> = common::decode(&stream)
            .iter()
            .map(|frame| Shown {
                scan: frame.scan(),
                sample_aspect_ratio: frame.sample_aspect_ratio().unwrap_or((1, 1)),
                is_full_range: frame.is_full_range(),
                colours: frame.colour_description().map_or([2; 3], |colours| {
                    [
                        colours.colour_primaries,
                        colours.transfer_characteristics,
                        colours.matrix_coefficients,
                    ]
                }),
            })
            .collect();
        assert_eq!(ours.len(), 60, "{options}");
        // Otherwise the messages were not used at all.
        let is_mixed = ours.iter().any(|shown| shown.scan != ours[0].scan);
        assert_eq!(is_mixed, changes_timing, "{options}");
        for (i, (ours, expected)) in ours.iter().zip(&expected).enumerate() {
            assert_eq!(ours, expected, "{options}, frame {i}");
        }
        assert_eq!(ours.len(), expected.len(), "{options}");
    }
    std::fs::remove_file(&path).unwrap();
}

/// Streams that can be started in other places than key frames.
const STARTS: [(&str, &str); 12] = [
    ("main", "intra-refresh=1:keyint=20:bframes=0"),
    ("main", "intra-refresh=1:keyint=24:bframes=0:ref=4:slices=3"),
    (
        "main",
        "intra-refresh=1:keyint=24:bframes=2:b-adapt=0:ref=3",
    ),
    (
        "high",
        "intra-refresh=1:keyint=17:bframes=3:b-adapt=0:ref=4:cabac=0",
    ),
    (
        "high",
        "intra-refresh=1:keyint=30:bframes=2:b-adapt=0:direct=temporal",
    ),
    (
        "high",
        "intra-refresh=1:keyint=20:ref=2:weightp=2:threads=2:sliced-threads=1",
    ),
    ("main", "open-gop=1:keyint=15:bframes=3:b-adapt=0:ref=3"),
    (
        "high",
        "open-gop=1:keyint=15:bframes=3:b-adapt=0:ref=3:b-pyramid=normal:direct=temporal",
    ),
    (
        "high",
        "open-gop=1:keyint=9:bframes=2:b-adapt=0:b-pyramid=strict:cabac=0",
    ),
    (
        "high",
        "open-gop=1:keyint=15:bframes=2:b-adapt=0:ref=2:tff=1",
    ),
    (
        "high",
        "open-gop=1:keyint=12:bframes=3:b-adapt=0:ref=4:bff=1:direct=temporal",
    ),
    (
        "high",
        "intra-refresh=1:keyint=20:bframes=2:b-adapt=0:nal-hrd=vbr:vbv-maxrate=500:vbv-bufsize=500",
    ),
];

#[test]
#[ignore = "needs ffmpeg with libx264"]
fn starts_in_the_middle() {
    let dir = std::env::temp_dir().join(format!("r264-starts-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::thread::scope(|scope| {
        for (i, (profile, options)) in STARTS.into_iter().enumerate() {
            let path = dir.join(format!("{i}.h264"));
            scope.spawn(move || {
                let options = format!("{options}:min-keyint=1:scenecut=0");
                let source = "testsrc2=size=112x80:rate=25,noise=alls=12:allf=t";
                let status = Command::new("ffmpeg")
                    .args(["-v", "error", "-y", "-f", "lavfi", "-i", source])
                    .args(["-frames:v", "90", "-pix_fmt", "yuv420p", "-c:v", "libx264"])
                    .args(["-profile:v", profile, "-qp", "30"])
                    .args(["-x264-params", &options, "-f", "h264"])
                    .arg(&path)
                    .status()
                    .expect("ffmpeg should be installed");
                assert!(status.success(), "{options}");
                let stream = std::fs::read(&path).unwrap();
                assert!(common::check_starts(&stream, &options) >= 2, "{options}");
            });
        }
    });
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
#[ignore = "needs ffmpeg with libx264"]
fn captions_match_ffmpeg() {
    let path = std::env::temp_dir().join(format!("r264-captions-{}.h264", std::process::id()));
    let mut random = 1u32;
    let mut random = |n: u32| {
        random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (random >> 16) % n
    };
    let source = "testsrc2=size=96x64:rate=25";
    let status = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-f", "lavfi", "-i", source])
        .args(["-frames:v", "60", "-pix_fmt", "yuv420p", "-c:v", "libx264"])
        .args(["-x264-params", "bframes=3:b-adapt=0:slices=2", "-f", "h264"])
        .arg(&path)
        .status()
        .expect("ffmpeg should be installed");
    assert!(status.success());
    let mut stream = Vec::new();
    for unit in nal::annex_b_units(&std::fs::read(&path).unwrap()) {
        let is_first_slice = matches!(unit[0] & 0x1f, 1 | 5) && unit[1] & 0x80 != 0;
        if is_first_slice && random(4) > 0 {
            let packets = (0..1 + random(31)).map(|_| [0; 3].map(|_: u8| random(4) as u8 * 85));
            stream.extend([0, 0, 0, 1]);
            stream.extend(common::captions(&packets.collect::<Vec<_>>()));
        }
        stream.extend([0, 0, 0, 1]);
        stream.extend(unit);
    }
    std::fs::write(&path, &stream).unwrap();
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-f", "lavfi", "-i"])
        .arg(format!("movie={}[out+subcc]", path.display()))
        .args(["-map", "0:s", "-c", "copy", "-f", "data", "-"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let frames = common::decode(&stream);
    let ours: Vec<u8> = frames.iter().flat_map(|f| f.captions()).flatten().collect();
    assert!(ours.len() > 1000);
    assert!(
        ours == output.stdout,
        "{} {}",
        ours.len(),
        output.stdout.len()
    );
    std::fs::remove_file(&path).unwrap();
}

/// A SEI NAL unit with a random picture timing message, for streams without
/// parameters of the hypothetical reference decoder.
fn picture_timing(options: &str, is_fields: bool, random: &mut impl FnMut(u32) -> u32) -> Vec<u8> {
    let in_order = if options.contains("bff=1") { 4 } else { 3 };
    let pic_struct = match is_fields {
        true => [0, in_order, in_order, in_order + 2][random(4) as usize],
        false => [0, 3, 3, 4, 4, 5, 6, 7, 8][random(9) as usize],
    };
    let timestamps = [1, 0, 0, 2, 2, 3, 3, 2, 3][pic_struct as usize];
    let mut bits = format!("{pic_struct:04b}");
    for _ in 0..timestamps {
        // FFmpeg does not look at the timestamps of the other kinds. For whole
        // frames that are interlaced, it takes the bottom field for the first.
        if pic_struct == 0 || pic_struct > 4 || random(2) == 0 {
            bits.push('0');
            continue;
        }
        bits += &format!("1{:02b}{:06b}1{:010b}", random(3), 1, random(1024));
        bits += &format!("{:017b}{:024b}", 1 + random(1000), 1 + random(1000));
    }
    if bits.len() % 8 != 0 {
        bits.push('1');
    }
    let byte = |bits: &[u8]| (0..8).fold(0, |b, i| b << 1 | u8::from(bits.get(i) == Some(&b'1')));
    let payload: Vec<u8> = bits.as_bytes().chunks(8).map(byte).collect();
    let mut unit = vec![6, 1, payload.len() as u8];
    for byte in payload.into_iter().chain([0x80]) {
        if byte <= 3 && unit.ends_with(&[0, 0]) {
            unit.push(3);
        }
        unit.push(byte);
    }
    unit
}

/// The same from FFmpeg.
fn ffmpeg_shows(path: &Path) -> Vec<Shown> {
    let output = Command::new("ffprobe")
        .args(["-v", "error", "-threads", "1", "-show_frames"])
        .args(["-select_streams", "v", "-of", "compact"])
        .arg(path)
        .output()
        .unwrap();
    let text = String::from_utf8(output.stdout).unwrap();
    let frames = text.lines().filter(|line| line.starts_with("frame"));
    frames
        .map(|line| {
            let get = |name: &str| {
                let mut fields = line.split('|').filter_map(|field| field.split_once('='));
                fields.find(|field| field.0 == name).map_or("", |f| f.1)
            };
            let code = |name: &str| match get(name) {
                "bt2020" | "bt2020nc" => 9,
                "smpte2084" => 16,
                "smpte170m" => 6,
                "unknown" | "" => 2,
                other => panic!("{other}"),
            };
            let ratio = get("sample_aspect_ratio").split_once(':');
            let ratio = ratio.map(|(w, h)| (w.parse().unwrap(), h.parse().unwrap()));
            Shown {
                scan: match (get("interlaced_frame"), get("top_field_first")) {
                    ("0", _) => Scan::Progressive,
                    (_, "1") => Scan::TopFieldFirst,
                    _ => Scan::BottomFieldFirst,
                },
                sample_aspect_ratio: ratio.unwrap_or((1, 1)),
                is_full_range: get("color_range") == "pc",
                colours: ["color_primaries", "color_transfer", "color_space"].map(code),
            }
        })
        .collect()
}
