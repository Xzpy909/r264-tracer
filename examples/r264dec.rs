//! Decodes a raw H.264 stream (Annex B) into a raw file with the planes
//! of each frame: Y, Cb, Cr, or green, blue, red.
//!
//! Most video is 4:2:0 with 8 bits, which FFmpeg calls `yuv420p`. Above 8 bits,
//! each sample takes two bytes, low byte first: `yuv420p10le`. With 4:2:2 chroma
//! it is `yuv422p` or `yuv422p10le`, with 4:4:4 `yuv444p` or `yuv444p10le`, and
//! RGB is `gbrp` or `gbrp10le`. For 12 or 14 bits, put that in place of the 10.
//!
//! ```sh
//! cargo run --release --example r264dec -- clip.h264 clip.yuv
//! ```
//!
//! With `--views` after that, the other views of 3D video go into files of their
//! own, such as `clip.yuv.1` for view 1. With `--layers`, all layers of scalable
//! video are decoded and not only the basic one. With `--alpha`, the opacity of video
//! that has it goes into `clip.yuv.alpha`, one byte for each place.

#[path = "shared/version.rs"]
mod version;

use std::collections::{BTreeMap, btree_map::Entry};
use std::ffi::OsString;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::process::ExitCode;

use r264_tracer::{Decoder, Frame, nal};

const NAME: &str = "r264dec";

const HELP: &str = "\
Decodes a raw H.264 stream into a raw file with the planes of each frame.

r264dec INPUT OUTPUT [OPTION]

  --views     The other views of 3D video go into files of their own, such as
              OUTPUT.1
  --layers    Decodes all layers of scalable video, and not only the basic one
  --alpha     The opacity of video that has it goes into OUTPUT.alpha
  --help, --version

It does not read MP4 and MKV files. FFmpeg can take the stream out of them:
  ffmpeg -i in.mp4 -c copy -bsf:v h264_mp4toannexb out.h264";

fn main() -> ExitCode {
    if version::is_asked(NAME, HELP) {
        return ExitCode::SUCCESS;
    }
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let mut decoder = Decoder::new();
    let (input, output) = match args.as_slice() {
        [input, output] => (input, output),
        [input, output, option] if option == "--views" => {
            decoder.decode_all_views(true);
            (input, output)
        }
        [input, output, option] if option == "--layers" => {
            decoder.decode_all_layers(true);
            (input, output)
        }
        [input, output, option] if option == "--alpha" => {
            decoder.decode_alpha(true);
            (input, output)
        }
        _ => {
            eprintln!("{}\n{HELP}", version::title(NAME));
            return ExitCode::FAILURE;
        }
    };
    match decode(decoder, input, output) {
        Ok((frames, errors)) => {
            eprintln!("{frames} frames, {errors} errors");
            if errors == 0 {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

/// Returns the number of frames and of errors.
fn decode(mut decoder: Decoder, input: &OsString, output: &OsString) -> io::Result<(usize, usize)> {
    let stream = std::fs::read(input)?;
    let mut out = BufWriter::new(File::create(output)?);
    let mut other_files = BTreeMap::new();
    let (mut frames, mut errors) = (0, 0);
    let mut drain = |decoder: &mut Decoder| -> io::Result<()> {
        while let Some(frame) = decoder.next_frame() {
            write(&frame, &mut out)?;
            for view in frame.views() {
                write(
                    view,
                    open(&mut other_files, output, view.view_id().to_string())?,
                )?;
            }
            if let Some(alpha) = frame.alpha() {
                let out = open(&mut other_files, output, "alpha".to_string())?;
                out.write_all(&alpha.to_bytes())?;
            }
            frames += 1;
        }
        Ok(())
    };
    for unit in nal::annex_b_units(&stream) {
        if let Err(error) = decoder.decode_nal(unit) {
            eprintln!("{error}");
            errors += 1;
        }
        drain(&mut decoder)?;
    }
    decoder.flush();
    drain(&mut decoder)?;
    out.flush()?;
    for out in other_files.values_mut() {
        out.flush()?;
    }
    Ok((frames, errors))
}

/// The file next to `output` with another ending, which is created the first time.
fn open<'a>(
    files: &'a mut BTreeMap<String, BufWriter<File>>,
    output: &OsString,
    ending: String,
) -> io::Result<&'a mut BufWriter<File>> {
    Ok(match files.entry(ending) {
        Entry::Occupied(entry) => entry.into_mut(),
        Entry::Vacant(entry) => {
            let mut name = output.clone();
            name.push(format!(".{}", entry.key()));
            entry.insert(BufWriter::new(File::create(name)?))
        }
    })
}

fn write(frame: &Frame, out: &mut impl Write) -> io::Result<()> {
    for plane in 0..3 {
        for row in frame.rows(plane).into_iter().flatten() {
            out.write_all(row)?;
        }
        // More than 8 bits: two bytes for each sample.
        for row in frame.rows_16(plane).into_iter().flatten() {
            let bytes: Vec<_> = row.iter().flat_map(|s| s.to_le_bytes()).collect();
            out.write_all(&bytes)?;
        }
    }
    Ok(())
}
