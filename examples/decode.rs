//! Decodes a raw H.264 stream (Annex B) into a raw file with the planes
//! of each frame: Y, Cb, Cr, or green, blue, red.
//!
//! Most video is 4:2:0 with 8 bits, which FFmpeg calls `yuv420p`. Above 8 bits,
//! each sample takes two bytes, low byte first: `yuv420p10le`. With 4:2:2 chroma
//! it is `yuv422p` or `yuv422p10le`, with 4:4:4 `yuv444p` or `yuv444p10le`, and
//! RGB is `gbrp` or `gbrp10le`. For 12 or 14 bits, put that in place of the 10.
//!
//! ```sh
//! cargo run --release --example decode -- clip.h264 clip.yuv
//! ```

use std::fs::File;
use std::io::{BufWriter, Write};
use std::process::ExitCode;

use r264_tracer::{Decoder, nal};

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [input, output] = args.as_slice() else {
        eprintln!("usage: decode <input.h264> <output.yuv>");
        return ExitCode::FAILURE;
    };
    let run = || -> std::io::Result<(usize, usize)> {
        let stream = std::fs::read(input)?;
        let mut out = BufWriter::new(File::create(output)?);
        let mut decoder = Decoder::new();
        let (mut frames, mut errors) = (0, 0);
        let mut drain = |decoder: &mut Decoder| -> std::io::Result<()> {
            while let Some(frame) = decoder.next_frame() {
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
                frames += 1;
            }
            out.flush()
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
