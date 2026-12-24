//! Decodes an MP4 or MKV file or a raw H.264 stream (Annex B) into a raw I420 file.
//!
//! Above 8 bits, each sample takes two bytes, low byte first. FFmpeg calls that
//! `yuv420p10le`.
//!
//! ```sh
//! cargo run --release --example decode -- clip.mp4 clip.yuv
//! ```

use std::fs::File;
use std::io::{BufWriter, Write};
use std::process::ExitCode;

use r264_tracer::container::{self, VideoFile};
use r264_tracer::{Decoder, nal};

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [input, output] = args.as_slice() else {
        eprintln!("usage: decode <input> <output.yuv>");
        return ExitCode::FAILURE;
    };
    let run = || -> container::Result<(usize, usize)> {
        let file = match VideoFile::open(File::open(input)?) {
            Ok(file) => Some(file),
            // It may be a raw stream.
            Err(container::Error::UnknownFormat) => None,
            Err(error) => return Err(error),
        };
        let mut out = BufWriter::new(File::create(output)?);
        let mut decoder = Decoder::new();
        let (mut frames, mut errors) = (0, 0);
        let mut drain = |decoder: &mut Decoder| -> std::io::Result<()> {
            while let Some(frame) = decoder.next_frame() {
                if frame.rows(0).is_some() {
                    out.write_all(&frame.to_i420())?;
                } else {
                    // More than 8 bits: two bytes for each sample.
                    let samples = frame.to_i420_16();
                    let bytes: Vec<_> = samples.into_iter().flat_map(u16::to_le_bytes).collect();
                    out.write_all(&bytes)?;
                }
                frames += 1;
            }
            out.flush()
        };
        let mut check = |result: r264_tracer::Result<()>| {
            if let Err(error) = result {
                eprintln!("{error}");
                errors += 1;
            }
        };
        if let Some(mut file) = file {
            while let Some(packet) = file.next_packet()? {
                check(decoder.decode_packet(&packet));
                drain(&mut decoder)?;
            }
        } else {
            for unit in nal::annex_b_units(&std::fs::read(input)?) {
                check(decoder.decode_nal(unit));
                drain(&mut decoder)?;
            }
        }
        decoder.flush();
        drain(&mut decoder)?;
        Ok((frames, errors))
    };
    match run() {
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
