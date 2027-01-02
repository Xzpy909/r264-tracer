//! Encodes a video without compression (YUV4MPEG2, `.y4m`) as a raw H.264 stream
//! (Annex B). It has to be 4:2:0 with 8 bits. FFmpeg can make such a file from any
//! other video, or send it over the standard input:
//!
//! ```sh
//! cargo run --release --features unstable-encoder --example r264enc -- clip.y4m clip.h264
//! ffmpeg -i clip.mp4 -pix_fmt yuv420p -f yuv4mpegpipe - | r264enc - clip.h264
//! ```
//!
//! `--help` explains the options.

#[path = "shared/version.rs"]
mod version;

use std::error::Error;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, IsTerminal, Write};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use r264_tracer::ColourDescription;
use r264_tracer::encoder::{
    Analysis, Encoder, FirstPass, Image, MaxBitrate, Profile, RateControl, Settings,
};

const NAME: &str = "r264enc";

const HELP: &str = "\
Encodes a y4m video as a raw H.264 stream.

r264enc INPUT OUTPUT [OPTIONS]
A - in place of the input stands for the standard input.

Quality and size
  --quality 0-51      Smaller looks better and needs more data. Default: 23
  --speed 0-MAX_SPEED         0 makes the smallest files, MAX_SPEED is the fastest. Default: 2
  --bitrate NUMBER    Kilobits per second on average, in place of a quality
  --passes 1|2        With 2, it reads the input twice to reach the bit rate
                      with about the same quality everywhere
  --pass 1|2          Only one of these two passes, for piped videos. The first
                      one has no OUTPUT
  --stats FILE        Where pass 1 stores what pass 2 needs
  --max-bitrate NUMBER[:BUFFER]
                      The most that a player has to read per second, and how
                      much it can store, both in kilobits
  --quantizer 0-51    The same quantizer everywhere, in place of a quality
  --masking true|false
                      Whether noisy areas may lose more. Default: true
  --frequency-weighting true|false
                      Whether the finest detail may lose more, which is hard
                      to see. Default: true
  --denoise true|false
                      Whether frames that others depend on lose noise, which
                      makes noisy videos smaller. Default: true

Frames
  --key-frames NUMBER The most frames from one key frame to the next. Players can
                      start at these. Default: 250
  --b-frames 0-16     The most B-frames in a row. Default: 7
  --references 1-16   How many other frames one can be predicted from. Default: 3
  --lookahead 0-250   How many frames it looks ahead. Default: 40
  --threads NUMBER    Default: one for each core

Simple players
  --profile high|main|baseline
                      baseline has no B-frames. Default: high
  --cabac true|false  false makes larger files that need less work. Default: true

Picture, if the input does not tell
  --colours P:T:M     The numbers of the standard for primaries, transfer function
                      and matrix. 1:1:1 stands for BT.709
  --full-range true|false
                      Whether black is 0 and white is 255
  --sample-size W:H   The shape of pixels, such as 64:45 for wide ones

  --help, --version

Any video, and then an MKV file with the sound of the original (the second program
is a part of MKVToolNix):
  ffmpeg -v error -i in.mp4 -pix_fmt yuv420p -f yuv4mpegpipe - | r264enc - out.h264
  mkvmerge -o out.mkv out.h264 --no-video in.mp4";

fn main() -> ExitCode {
    let help = HELP.replace("MAX_SPEED", &Settings::MAX_SPEED.to_string());
    if version::is_asked(NAME, &help) {
        return ExitCode::SUCCESS;
    }
    let args: Vec<_> = std::env::args().skip(1).collect();
    eprintln!("{}", version::title(NAME));
    if args.is_empty() {
        eprintln!("{help}");
        return ExitCode::FAILURE;
    }
    match encode(&args) {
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

fn encode(args: &[String]) -> Result<(), Box<dyn Error>> {
    let (mut files, mut options) = (Vec::new(), Vec::new());
    let mut args = args.iter().map(String::as_str);
    while let Some(arg) = args.next() {
        match arg.starts_with("--") {
            true => options.push((arg, args.next().ok_or(format!("{arg} needs a value"))?)),
            false => files.push(arg),
        }
    }
    let &[name, ref output @ ..] = files.as_slice() else {
        return Err("the input is missing. --help explains what to write".into());
    };
    if output.len() > 1 {
        return Err(format!("there is a file too many: {}", output[1]).into());
    }

    let mut input = Input::open(name)?;
    let mut settings = input.settings.clone();
    let mut passes = Passes::One;
    let mut stats = None;
    for (option, value) in options {
        match (option, value) {
            ("--passes", "1") => passes = Passes::One,
            ("--passes", "2") => passes = Passes::Both,
            ("--pass", "1") => passes = Passes::First,
            ("--pass", "2") => passes = Passes::Second,
            ("--stats", _) => stats = Some(value),
            _ => set(&mut settings, option, value)
                .map_err(|error| format!("{option} {value}: {error}"))?,
        }
    }

    let output = output.first().ok_or("the output is missing");
    if !matches!(passes, Passes::First) {
        output?;
    }
    let stats = || stats.ok_or("--pass needs --stats");
    let analysis = match passes {
        Passes::One => None,
        Passes::Both if name == "-" => return Err("--passes 2 needs a file".into()),
        Passes::Both => {
            let analysis = first_pass(&mut input, settings.clone())?;
            input = Input::open(name)?;
            Some(analysis)
        }
        Passes::First => {
            let path = stats()?;
            let analysis = first_pass(&mut input, settings)?;
            return Ok(std::fs::write(path, analysis.to_string())?);
        }
        Passes::Second => Some(std::fs::read_to_string(stats()?)?.parse()?),
    };
    let frame_rate = settings.frame_rate;
    let mut encoder = match &analysis {
        None => Encoder::new(settings)?,
        Some(analysis) => Encoder::with_analysis(settings, analysis)?,
    };
    let mut out = BufWriter::new(File::create(output?)?);
    let mut size = 0;
    let mut write = |encoder: &mut Encoder| -> io::Result<()> {
        while let Some(packet) = encoder.next_packet() {
            size += packet.data.len();
            out.write_all(&packet.data)?;
        }
        Ok(())
    };
    let mut progress = Progress::new(input.frames);
    while let Some(image) = input.next_image()? {
        encoder.encode(&image, progress.frames)?;
        write(&mut encoder)?;
        progress.add();
    }
    encoder.flush();
    write(&mut encoder)?;
    out.flush()?;
    let rate = frame_rate.filter(|_| progress.frames > 0);
    let rate = rate.map_or(String::new(), |(frames, seconds)| {
        let seconds = progress.frames as f64 * f64::from(seconds) / f64::from(frames);
        format!(" ({:.0} kbit/s)", size as f64 * 8.0 / 1000.0 / seconds)
    });
    progress.finish(&format!("{size} bytes{rate}"));
    Ok(())
}

/// Finds out how many bits the frames need.
fn first_pass(input: &mut Input, settings: Settings) -> Result<Analysis, Box<dyn Error>> {
    let mut pass = FirstPass::new(settings)?;
    let mut progress = Progress::new(input.frames);
    while let Some(image) = input.next_image()? {
        pass.add(&image)?;
        progress.add();
    }
    let analysis = pass.finish();
    progress.finish("first pass");
    Ok(analysis)
}

/// Changes a setting.
fn set(settings: &mut Settings, option: &str, value: &str) -> Result<(), Box<dyn Error>> {
    match option {
        "--quantizer" => settings.rate_control = RateControl::Quantizer(value.parse()?),
        "--quality" => settings.rate_control = RateControl::Quality(value.parse()?),
        "--bitrate" => settings.rate_control = RateControl::Bitrate(kilobits(value)?),
        "--speed" => settings.speed = value.parse()?,
        "--threads" => settings.threads = value.parse()?,
        "--max-bitrate" => {
            let (rate, buffer) = value.split_once(':').unwrap_or((value, value));
            settings.max_bitrate = Some(MaxBitrate {
                bits_per_second: kilobits(rate)?,
                buffer: kilobits(buffer)?,
            });
        }
        "--lookahead" => settings.lookahead = value.parse()?,
        "--masking" => settings.masking = value.parse()?,
        "--frequency-weighting" => settings.frequency_weighting = value.parse()?,
        "--denoise" => settings.denoise = value.parse()?,
        "--key-frames" => settings.key_frame_interval = value.parse()?,
        "--references" => settings.reference_frames = value.parse()?,
        "--b-frames" => settings.b_frames = value.parse()?,
        "--profile" => {
            settings.profile = match value {
                "baseline" => Profile::Baseline,
                "main" => Profile::Main,
                "high" => Profile::High,
                _ => return Err("there is no such profile".into()),
            };
        }
        "--cabac" => settings.cabac = value.parse()?,
        "--colours" => {
            let codes: Result<Vec<u8>, _> = value.split(':').map(str::parse).collect();
            let [primaries, transfer, matrix] = codes?[..] else {
                return Err("there have to be three numbers".into());
            };
            settings.colour_description = Some(ColourDescription {
                colour_primaries: primaries,
                transfer_characteristics: transfer,
                matrix_coefficients: matrix,
            });
        }
        "--full-range" => settings.is_full_range = value.parse()?,
        "--sample-size" => {
            let size = ratio(value).ok_or("there have to be two numbers")?;
            settings.sample_aspect_ratio = Some(size);
        }
        _ => return Err("there is no such option. --help has a list".into()),
    }
    Ok(())
}

/// Reads a number of kilobits.
fn kilobits(value: &str) -> Result<u32, Box<dyn Error>> {
    let bits = value.parse::<u32>()?.checked_mul(1000);
    bits.ok_or_else(|| "this is too much".into())
}

/// Reads two numbers with a colon between them.
fn ratio(value: &str) -> Option<(u16, u16)> {
    let (first, second) = value.split_once(':')?;
    Some((first.parse().ok()?, second.parse().ok()?))
}

/// Tells how far the work is.
struct Progress {
    frames: i64,
    /// How many there are going to be, if that is known.
    all: Option<u64>,
    start: Instant,
    /// When it was shown the last time. Nothing is, if nobody sees it.
    shown: Option<Instant>,
}

impl Progress {
    fn new(all: Option<u64>) -> Progress {
        let start = Instant::now();
        Progress {
            frames: 0,
            all,
            start,
            shown: io::stderr().is_terminal().then_some(start),
        }
    }

    fn per_second(&self) -> f64 {
        self.frames as f64 / self.start.elapsed().as_secs_f64().max(1e-9)
    }

    fn add(&mut self) {
        self.frames += 1;
        let Some(shown) = &mut self.shown else { return };
        if shown.elapsed() < Duration::from_secs(1) {
            return;
        }
        *shown = Instant::now();
        let all = self.all.map_or(String::new(), |all| format!(" of {all}"));
        // The spaces are for what is left of a longer line.
        eprint!(
            "\r{}{all} frames, {:.1} per second   ",
            self.frames,
            self.per_second()
        );
    }

    fn finish(&self, result: &str) {
        let (start, end) = match self.shown {
            Some(_) => ("\r", "   "),
            None => ("", ""),
        };
        let (frames, speed) = (self.frames, self.per_second());
        eprintln!("{start}{frames} frames, {speed:.1} per second, {result}{end}");
    }
}

/// A y4m video.
struct Input {
    reader: Box<dyn BufRead>,
    /// How many frames there are, if that is known.
    frames: Option<u64>,
    /// The usual ones, with what the file tells.
    settings: Settings,
    /// How many samples an image has in all planes.
    size: usize,
    /// Those of the last image.
    samples: Vec<u8>,
}

impl Input {
    fn open(name: &str) -> Result<Input, Box<dyn Error>> {
        let in_file = |error| format!("{name}: {error}");
        let (mut reader, length): (Box<dyn BufRead>, _) = match name {
            "-" => (Box::new(io::stdin().lock()), None),
            _ => {
                let file = File::open(name).map_err(in_file)?;
                let length = file.metadata().map_or(0, |data| data.len());
                (Box::new(BufReader::new(file)), Some(length))
            }
        };
        let header = read_line(&mut reader)?;
        let Some(fields) = header.strip_prefix("YUV4MPEG2") else {
            return Err(explain_format(name).into());
        };
        let settings = read_header(fields)?;
        // Sizes that are not possible are errors later.
        let size = settings.width.saturating_mul(settings.height);
        let size = size.saturating_mul(3) / 2;
        // Before each frame there is a line with one word.
        let frames = length.map(|length| length / (size as u64 + 6));
        Ok(Input {
            reader,
            frames: frames.filter(|&frames| frames > 0),
            settings,
            size,
            samples: Vec::new(),
        })
    }

    fn next_image(&mut self) -> Result<Option<Image<'_>>, Box<dyn Error>> {
        if read_line(&mut self.reader)?.is_empty() {
            return Ok(None);
        }
        self.samples.resize(self.size, 0);
        let result = self.reader.read_exact(&mut self.samples);
        result.map_err(|_| "the last frame of the input is not complete")?;
        let (width, height) = (self.settings.width, self.settings.height);
        Ok(Some(Image::from_i420(&self.samples, width, height)?))
    }
}

/// Reads a line, which is empty only at the end.
fn read_line(input: &mut dyn BufRead) -> io::Result<String> {
    let mut line = Vec::new();
    input.read_until(b'\n', &mut line)?;
    Ok(String::from_utf8_lossy(&line).into_owned())
}

/// Tells how to turn an input into the right format.
fn explain_format(name: &str) -> String {
    if name != "-" {
        return format!(
            "{name} is not a y4m file. FFmpeg can turn it into one:\n  \
             ffmpeg -v error -i {name} -pix_fmt yuv420p -f yuv4mpegpipe - | {NAME} - out.h264"
        );
    }
    let mut text = "the input is not a y4m video".to_string();
    if cfg!(windows) {
        // It takes the data for text, and changes it.
        text += ". PowerShell before version 7.4 damages data between\n\
                 programs. Use the Command Prompt, or a newer PowerShell.";
    }
    text
}

/// Reads the fields in the first line of a file.
fn read_header(fields: &str) -> Result<Settings, Box<dyn Error>> {
    let (mut width, mut height, mut rate) = (0, 0, None);
    let (mut sample_size, mut is_full_range) = (None, false);
    for field in fields.split_whitespace() {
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
