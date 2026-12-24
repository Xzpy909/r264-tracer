//! Checks the official conformance streams (ITU-T H.264.1). They are not part
//! of this repository. To run the test, unpack each archive of
//! <https://www.itu.int/wftp3/av-arch/jvt-site/draft_conformance/> (`AVCv1` for
//! the main set, `FRExt` for the High profiles and `Professional_profiles` for
//! more of them) into a directory of its own,
//! all in one place:
//!
//! ```sh
//! R264_CONFORMANCE=path/to/them cargo test --release --test conformance -- --ignored --nocapture
//! ```

mod common;

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use r264_tracer::{Decoder, Error, nal};

enum Outcome {
    Match(usize),
    /// The archive has no frames to compare with.
    NoReference(usize),
    Unsupported(&'static str),
    Failure(String),
}

fn find(dir: &Path, extensions: &[&str]) -> Vec<PathBuf> {
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            let extension = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            extensions.contains(&extension.to_lowercase().as_str())
        })
        .collect();
    files.sort();
    files
}

fn check(dir: &Path) -> Outcome {
    let streams = find(
        dir,
        &["264", "h264", "jsv", "jvt", "avc", "26l", "bit", "bits"],
    );
    // Some streams come with two versions, for example with and without
    // repeated frames. A decoder may produce either.
    let references = find(dir, &["yuv", "qcif"]);
    let stream = match &streams[..] {
        [stream] => Some(stream),
        // Several in one archive: take the one that has a reference.
        _ => streams
            .iter()
            .find(|s| references.iter().any(|r| r.file_stem() == s.file_stem())),
    };
    let Some(stream) = stream else {
        return Outcome::Failure(format!("streams: {streams:?}"));
    };
    let stream = std::fs::read(stream).unwrap();
    let mut outcome = compare(&stream, None, 0);
    for reference in &references {
        let reference = std::fs::read(reference).unwrap();
        outcome = compare(&stream, Some(&reference), 0);
        if matches!(outcome, Outcome::Match(_)) {
            // Threads must make no difference.
            outcome = compare(&stream, Some(&reference), 3);
        }
        if !matches!(outcome, Outcome::Failure(_)) {
            break;
        }
    }
    outcome
}

fn compare(stream: &[u8], reference: Option<&[u8]>, threads: usize) -> Outcome {
    let mut decoder = Decoder::with_threads(threads);
    let mut error = None;
    let mut at = 0;
    let mut frames = 0;
    let mut difference = None;
    let mut compare = |decoder: &mut Decoder| {
        while let Some(frame) = decoder.next_frame() {
            let ours = common::raw(&frame);
            let expected = reference.map(|r| r.get(at..at + ours.len()));
            if expected.is_some_and(|e| e != Some(&ours)) {
                difference.get_or_insert(frames);
            }
            at += ours.len();
            frames += 1;
        }
    };
    for unit in nal::annex_b_units(stream) {
        match decoder.decode_nal(unit) {
            Err(Error::Unsupported(what)) => return Outcome::Unsupported(what),
            Err(e) => {
                error.get_or_insert(e);
            }
            Ok(()) => {}
        }
        compare(&mut decoder);
    }
    decoder.flush();
    compare(&mut decoder);
    if let Some(error) = error {
        return Outcome::Failure(error.to_string());
    }
    let Some(reference) = reference else {
        return Outcome::NoReference(frames);
    };
    if let Some(frame) = difference {
        return Outcome::Failure(format!("frame {frame} of {frames} differs"));
    }
    if at != reference.len() {
        return Outcome::Failure(format!("{at} bytes instead of {}", reference.len()));
    }
    Outcome::Match(frames)
}

#[test]
#[ignore = "needs the conformance streams"]
fn conformance_streams() {
    let root = std::env::var_os("R264_CONFORMANCE").expect("R264_CONFORMANCE should be set");
    let mut dirs: Vec<_> = std::fs::read_dir(root)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    dirs.sort();
    let queue = Mutex::new(dirs.iter());
    let outcomes = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                loop {
                    let Some(dir) = queue.lock().unwrap().next() else {
                        break;
                    };
                    let outcome = check(dir);
                    let name = dir.file_name().unwrap().to_string_lossy();
                    outcomes.lock().unwrap().push((name, outcome));
                }
            });
        }
    });

    let mut outcomes = outcomes.into_inner().unwrap();
    outcomes.sort_by(|a, b| a.0.cmp(&b.0));
    let mut counts = [0; 4];
    for (name, outcome) in &outcomes {
        match outcome {
            Outcome::Match(frames) => {
                println!("{name}: {frames} frames match");
                counts[0] += 1;
            }
            Outcome::NoReference(frames) => {
                println!("{name}: {frames} frames without errors, nothing to compare with");
                counts[3] += 1;
            }
            Outcome::Unsupported(what) => {
                println!("{name}: not supported: {what}");
                counts[1] += 1;
            }
            Outcome::Failure(why) => {
                println!("{name}: FAILED: {why}");
                counts[2] += 1;
            }
        }
    }
    let [matching, unsupported, failed, unknown] = counts;
    println!(
        "{matching} match, {unknown} have no reference, {unsupported} not supported, {failed} failed"
    );
    assert!(matching > 0 && failed == 0);
}
