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
    "testsrc2=size=150x86:rate=5,noise=alls=40:allf=t",
    // Noise only, for large levels and I_PCM.
    "color=gray:size=64x48:rate=5,noise=alls=100:allf=t",
];

const QPS: [u8; 9] = [1, 5, 12, 18, 24, 29, 35, 42, 51];

/// x264 options and the number of frames to encode with them.
const OPTIONS: [(u32, &str); 18] = [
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

#[test]
#[ignore = "needs ffmpeg with libx264"]
fn matches_ffmpeg() {
    let dir = std::env::temp_dir().join(format!("r264-sweep-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::thread::scope(|scope| {
        for (i, source) in SOURCES.into_iter().enumerate() {
            let path = dir.join(format!("{i}.h264"));
            scope.spawn(move || {
                for qp in QPS {
                    for (frames, options) in OPTIONS {
                        compare(source, frames, qp, options, &path);
                    }
                }
            });
        }
    });
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Encodes some frames and compares both decoders' output.
fn compare(source: &str, frames: u32, qp: u8, options: &str, path: &Path) {
    let case = format!("{source} qp={qp} {options}");
    let status = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-f", "lavfi", "-i", source])
        .args([
            "-frames:v",
            &frames.to_string(),
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
        ])
        .args(["-profile:v", "baseline", "-qp", &qp.to_string()])
        .args(["-x264-params", options, "-f", "h264"])
        .arg(path)
        .status()
        .expect("ffmpeg should be installed");
    assert!(status.success(), "{case}");
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{case}");

    let decoded = common::decode(&std::fs::read(path).unwrap());
    let ours: Vec<u8> = decoded.iter().flat_map(|f| f.to_i420()).collect();
    assert_eq!(decoded.len(), frames as usize, "{case}");
    if let Some(at) = ours.iter().zip(&output.stdout).position(|(a, b)| a != b) {
        panic!("{case}: first difference at byte {at}");
    }
    assert_eq!(ours.len(), output.stdout.len(), "{case}");
}
