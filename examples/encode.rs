//! Encodes a video without compression (YUV4MPEG2, `.y4m`) as a raw H.264 stream
//! (Annex B). It has to be 4:2:0 with 8 bits. FFmpeg can make such a file from any
//! other video, or send it over the standard input:
//!
//! ```sh
//! cargo run --release --features unstable-encoder --example encode -- clip.y4m clip.h264
//! ffmpeg -i clip.mp4 -pix_fmt yuv420p -f yuv4mpegpipe - | encode - clip.h264
//! ```
//!
//! More options can follow:
//!
//! - `--quality 30` for smaller files than with the usual 23
//! - `--speed 4` for the fastest settings, or 0 for the smallest files
//! - `--threads 1` to use a single thread instead of one for each core
//! - `--bitrate 2000` for an average of 2000 kbit/s instead
//! - `--passes 2` to go through the file twice for that, with about the same quality
//!   everywhere
//! - `--pass 1` and then `--pass 2` for the same with two calls, which also works with the
//!   standard input. `--stats clip.txt` is the file that the first one writes instead of
//!   the output
//! - `--max-bitrate 4000:8000` for at most 4000 kbit/s with a buffer of 8000 kbit
//! - `--quantizer 30` for the same quantizer everywhere
//! - `--masking false` to treat smooth and noisy areas alike
//! - `--lookahead 0` to encode each frame as soon as possible
//! - `--key-frames 60` for a key frame at least every 60 frames
//! - `--profile baseline` or `main` for simple players
//! - `--cabac false` for less work in players, but larger files
//! - `--colours 1:1:1` to tell primaries, transfer function and matrix, here BT.709
//! - `--full-range true` if black is 0 and white is 255
//! - `--sample-size 64:45` for pixels that are wider than high, unless the file tells
//! - `--references 1` and `--b-frames 0`, which are simpler than the usual 3

use std::error::Error;
use std::ffi::OsStr;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use r264_tracer::ColourDescription;
use r264_tracer::encoder::{
    Analysis, Encoder, FirstPass, Image, MaxBitrate, Profile, RateControl, Settings,
};

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [input, output, options @ ..] = args.as_slice() else {
        eprintln!(
            "usage: encode <input.y4m> <output.h264> [--quality <0 to 51>] \
             [--speed <0 to {}>] [--threads <count>] [--bitrate <kbit/s>] [--passes <1 or 2>] \
             [--pass <1 or 2> --stats <file>] [--max-bitrate <kbit/s>[:<kbit>]] \
             [--quantizer <0 to 51>] [--masking <true or false>] [--lookahead <frames>] \
             [--key-frames <interval>] [--profile <baseline, main or high>] \
             [--cabac <true or false>] [--colours <n:n:n>] [--full-range <true or false>] \
             [--sample-size <w:h>] [--references <1 to 16>] [--b-frames <0 to 16>]",
            Settings::MAX_SPEED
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

/// What to do in which pass.
enum Passes {
    One,
    Both,
    First,
    Second,
}

fn open(input: &str) -> io::Result<Box<dyn BufRead>> {
    Ok(match input {
        "-" => Box::new(io::stdin().lock()),
        path => Box::new(BufReader::new(File::open(path)?)),
    })
}

fn encode(name: &str, output: &OsStr, options: &[String]) -> Result<(), Box<dyn Error>> {
    let mut input = open(name)?;
    let mut settings = read_header(&mut input)?;
    let mut passes = Passes::One;
    let mut stats = None;
    for option in options.chunks(2) {
        match option {
            [name, value] if name == "--quantizer" => {
                settings.rate_control = RateControl::Quantizer(value.parse()?);
            }
            [name, value] if name == "--quality" => {
                settings.rate_control = RateControl::Quality(value.parse()?);
            }
            [name, value] if name == "--speed" => settings.speed = value.parse()?,
            [name, value] if name == "--threads" => settings.threads = value.parse()?,
            [name, value] if name == "--bitrate" => {
                settings.rate_control = RateControl::Bitrate(kilobits(value)?);
            }
            [name, value] if name == "--passes" && value == "1" => passes = Passes::One,
            [name, value] if name == "--passes" && value == "2" => passes = Passes::Both,
            [name, value] if name == "--pass" && value == "1" => passes = Passes::First,
            [name, value] if name == "--pass" && value == "2" => passes = Passes::Second,
            [name, value] if name == "--stats" => stats = Some(value),
            [name, value] if name == "--max-bitrate" => {
                let (rate, buffer) = value.split_once(':').unwrap_or((value, value));
                settings.max_bitrate = Some(MaxBitrate {
                    bits_per_second: kilobits(rate)?,
                    buffer: kilobits(buffer)?,
                });
            }
            [name, value] if name == "--lookahead" => settings.lookahead = value.parse()?,
            [name, value] if name == "--masking" => settings.masking = value.parse()?,
            [name, value] if name == "--key-frames" => {
                settings.key_frame_interval = value.parse()?;
            }
            [name, value] if name == "--profile" => {
                settings.profile = match value.as_str() {
                    "baseline" => Profile::Baseline,
                    "main" => Profile::Main,
                    "high" => Profile::High,
                    _ => return Err(format!("unknown profile: {value}").into()),
                };
            }
            [name, value] if name == "--cabac" => settings.cabac = value.parse()?,
            [name, value] if name == "--colours" => {
                let codes: Result<Vec<u8>, _> = value.split(':').map(str::parse).collect();
                let [primaries, transfer, matrix] = codes?[..] else {
                    return Err("colours need three numbers".into());
                };
                settings.colour_description = Some(ColourDescription {
                    colour_primaries: primaries,
                    transfer_characteristics: transfer,
                    matrix_coefficients: matrix,
                });
            }
            [name, value] if name == "--full-range" => settings.is_full_range = value.parse()?,
            [name, value] if name == "--sample-size" => {
                settings.sample_aspect_ratio = Some(ratio(value).ok_or("invalid sample size")?);
            }
            [name, value] if name == "--references" => {
                settings.reference_frames = value.parse()?;
            }
            [name, value] if name == "--b-frames" => settings.b_frames = value.parse()?,
            _ => return Err(format!("unknown option: {}", option[0]).into()),
        }
    }

    let (width, height) = (settings.width, settings.height);
    let stats = || stats.ok_or("--pass needs --stats");
    let analysis = match passes {
        Passes::One => None,
        Passes::Both if name == "-" => return Err("--passes 2 needs a file".into()),
        Passes::Both => {
            let analysis = first_pass(&mut input, settings.clone())?;
            input = open(name)?;
            read_header(&mut input)?;
            Some(analysis)
        }
        Passes::First => {
            let path = stats()?;
            let analysis = first_pass(&mut input, settings)?;
            return Ok(std::fs::write(path, analysis.to_string())?);
        }
        Passes::Second => Some(std::fs::read_to_string(stats()?)?.parse()?),
    };
    let mut encoder = match &analysis {
        None => Encoder::new(settings)?,
        Some(analysis) => Encoder::with_analysis(settings, analysis)?,
    };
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

/// Finds out how many bits the frames need.
fn first_pass(input: &mut dyn BufRead, settings: Settings) -> Result<Analysis, Box<dyn Error>> {
    let (width, height) = (settings.width, settings.height);
    let mut pass = FirstPass::new(settings)?;
    let mut image = vec![0; width * height * 3 / 2];
    let mut time = Duration::ZERO;
    while !read_line(input)?.is_empty() {
        input.read_exact(&mut image)?;
        let start = Instant::now();
        pass.add(&Image::from_i420(&image, width, height)?)?;
        time += start.elapsed();
    }
    let start = Instant::now();
    let analysis = pass.finish();
    time += start.elapsed();
    eprintln!(
        "first pass: {} frames, {:.1} ms per frame",
        analysis.frames(),
        time.as_secs_f64() * 1000.0 / analysis.frames().max(1) as f64
    );
    Ok(analysis)
}

/// Reads a number of kilobits.
fn kilobits(value: &str) -> Result<u32, Box<dyn Error>> {
    let bits = value.parse::<u32>()?.checked_mul(1000);
    bits.ok_or_else(|| "too many kilobits".into())
}

/// Reads two numbers with a colon between them.
fn ratio(value: &str) -> Option<(u16, u16)> {
    let (first, second) = value.split_once(':')?;
    Some((first.parse().ok()?, second.parse().ok()?))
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
    let (mut sample_size, mut is_full_range) = (None, false);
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
            // 0:0 stands for an unknown one here, too.
            "A" => sample_size = ratio(value).filter(|size| size.0 != 0 && size.1 != 0),
            "X" => is_full_range |= value == "COLORRANGE=FULL",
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
    settings.sample_aspect_ratio = sample_size;
    settings.is_full_range = is_full_range;
    Ok(settings)
}
