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

/// The same for the High 4:2:2 profile, with 8 and with 10 bits per sample.
const HIGH_422: [(u32, &str); 12] = [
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
                    for profile in ["lossless", "lossless-10", "lossless-422", "lossless-422-10"] {
                        compare(source, frames, 0, profile, options, &path);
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
                    for (frames, options) in HIGH_422 {
                        compare(source, frames, qp, "high422", options, &path);
                        if qp >= 9 || !options.contains("cqm") {
                            compare(source, frames, qp, "high422-10", options, &path);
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
        "lossless" => ("high444", "yuv420p"),
        "lossless-10" => ("high444", "yuv420p10le"),
        "lossless-422" => ("high444", "yuv422p"),
        "lossless-422-10" => ("high444", "yuv422p10le"),
        _ => (profile, "yuv420p"),
    };
    let status = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-f", "lavfi", "-i", source])
        .args([
            "-frames:v",
            &frames.to_string(),
            "-pix_fmt",
            format,
            "-c:v",
            "libx264",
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
    if let Some(at) = ours.iter().zip(&output.stdout).position(|(a, b)| a != b) {
        panic!("{case}: first difference at byte {at}");
    }
    assert_eq!(ours.len(), output.stdout.len(), "{case}");
}
