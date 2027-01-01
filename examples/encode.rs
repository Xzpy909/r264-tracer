//! Encodes a video without compression (YUV4MPEG2, `.y4m`) as a raw H.264 stream
//! (Annex B). It has to be 4:2:0 with 8 bits. FFmpeg can make such a file from any
//! other video, or send it over the standard input:
//!
//! ```sh
//! cargo run --release --features unstable-encoder --example encode -- clip.y4m clip.h264
//! ffmpeg -i clip.mp4 -pix_fmt yuv420p -f yuv4mpegpipe - | encode - clip.h264
//! ```
//!
//! After that, `--quantizer 30` sets the quantizer and `--key-frames 60` after how
//! many frames there is a key frame. `--references 1` is faster than the usual 3, and so is
//! `--b-frames 0`.

use std::error::Error;
use std::ffi::OsStr;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use r264_tracer::encoder::{Encoder, Image, Settings};

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [input, output, options @ ..] = args.as_slice() else {
        eprintln!(
            "usage: encode <input.y4m> <output.h264> [--quantizer <0 to 51>] \
             [--key-frames <interval>] [--references <1 to 16>] [--b-frames <0 to 16>]"
        );
        return ExitCode::FAILURE;
    };
    match encode(input, output.as_ref(), options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn encode(input: &str, output: &OsStr, options: &[String]) -> Result<(), Box<dyn Error>> {
    let mut input: Box<dyn BufRead> = match input {
        "-" => Box::new(io::stdin().lock()),
        path => Box::new(BufReader::new(File::open(path)?)),
    };
    let mut settings = read_header(&mut input)?;
    for option in options.chunks(2) {
        match option {
            [name, value] if name == "--quantizer" => settings.quantizer = value.parse()?,
            [name, value] if name == "--key-frames" => {
                settings.key_frame_interval = value.parse()?;
            }
            [name, value] if name == "--references" => {
                settings.reference_frames = value.parse()?;
            }
            [name, value] if name == "--b-frames" => settings.b_frames = value.parse()?,
            _ => return Err(format!("unknown option: {}", option[0]).into()),
        }
    }

    let (width, height) = (settings.width, settings.height);
    let mut encoder = Encoder::new(settings)?;
    let mut out = BufWriter::new(File::create(output)?);
    let mut image = vec![0; width * height * 3 / 2];
    let (mut frames, mut size, mut time) = (0, 0, Duration::ZERO);
    let mut write = |encoder: &mut Encoder| -> io::Result<()> {
        while let Some(packet) = encoder.next_packet() {
            size += packet.data.len();
            out.write_all(&packet.data)?;
        }
        Ok(())
    };
    while !read_line(&mut input)?.is_empty() {
        input.read_exact(&mut image)?;
        let start = Instant::now();
        encoder.encode(&Image::from_i420(&image, width, height)?, frames)?;
        time += start.elapsed();
        frames += 1;
        write(&mut encoder)?;
    }
    let start = Instant::now();
    encoder.flush();
    time += start.elapsed();
    write(&mut encoder)?;
    out.flush()?;
    eprintln!(
        "{frames} frames, {size} bytes, {:.1} ms per frame",
        time.as_secs_f64() * 1000.0 / frames.max(1) as f64
    );
    Ok(())
}

/// Reads a line, which is empty only at the end.
fn read_line(input: &mut dyn BufRead) -> io::Result<String> {
    let mut line = Vec::new();
    input.read_until(b'\n', &mut line)?;
    Ok(String::from_utf8_lossy(&line).into_owned())
}

/// Reads the first line of the file.
fn read_header(input: &mut dyn BufRead) -> Result<Settings, Box<dyn Error>> {
    let line = read_line(input)?;
    let mut fields = line.split_whitespace();
    if fields.next() != Some("YUV4MPEG2") {
        return Err("this is not a YUV4MPEG2 file".into());
    }
    let (mut width, mut height, mut rate) = (0, 0, None);
    for field in fields {
        let (name, value) = field.split_at_checked(1).ok_or("invalid header")?;
        match name {
            "W" => width = value.parse()?,
            "H" => height = value.parse()?,
            "F" => {
                let (frames, seconds) = value.split_once(':').ok_or("invalid frame rate")?;
                let (frames, seconds) = (frames.parse()?, seconds.parse()?);
                // 0:0 stands for an unknown one.
                rate = (frames != 0 && seconds != 0).then_some((frames, seconds));
            }
            "C" if !matches!(value, "420" | "420jpeg" | "420mpeg2" | "420paldv") => {
                return Err(format!("only 4:2:0 with 8 bits is possible, not {value}").into());
            }
            "I" if !matches!(value, "p" | "?") => {
                return Err("interlaced video is not possible".into());
            }
            _ => {}
        }
    }
    let mut settings = Settings::new(width, height);
    settings.frame_rate = rate;
    Ok(settings)
}
