//! Reaching a bit rate in two passes. The first one encodes the video quickly, only to see
//! how many bits its frames need. Then the second one knows which quality the whole video
//! can have. It is about the same everywhere, so complex scenes get more bits than simple
//! ones.
//!
//! While the second pass works, it compares the real sizes with the expected ones and
//! corrects the quantizer a bit.

use std::fmt;
use std::str::FromStr;

use super::effort::EFFORTS;
use super::lookahead::Role;
use super::rate::{LARGEST, Past, RESERVE, Rate, kind, step};
use super::{EncodeError, Encoder, Image, RateControl, Settings};

/// How many steps of the quantizer a picture may be away from what is right for the whole
/// video. An exact size is not worth more.
const TOLERANCE: f64 = 1.5;

/// The coarsest quantizer in the first pass. Beyond that there is hardly anything left in many
/// frames, so their sizes would not tell how large they are with a finer one.
const COARSEST: f64 = 38.0;

/// How many bits are left of those in the first pass with the same quantizer, for each kind of
/// picture. The second pass is more thorough. This is from real videos.
const REST: [f64; 4] = [0.9, 0.75, 0.7, 0.7];

/// How many average frames of a kind stand for the sizes being as expected, before there are
/// real ones.
const TRUST: f64 = 2.0;

/// The second pass plans again after one of so many parts of the rest. That takes time
/// for all frames that are left.
const REPLANNING: usize = 256;

/// How a frame came out of the first pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Measured {
    /// The number of the image.
    pub number: usize,
    pub role: Role,
    /// Without what the role adds.
    pub quantizer: f32,
    pub bits: u32,
}

impl Measured {
    /// Bits with a step of 1.
    fn need(&self) -> f64 {
        f64::from(self.bits) * step(self.quantizer.into())
    }
}

/// How many bits the frames of a video need. [`FirstPass`] finds this out, and
/// [`Encoder::with_analysis`] uses it to reach a bit rate.
///
/// To store it in a file, turn it into text with `to_string`, and back with `parse`.
#[derive(Debug, Clone, PartialEq)]
pub struct Analysis {
    structure: Structure,
    /// In decoding order.
    frames: Vec<Measured>,
}

/// The settings that decide about the kinds of frames. They have to be the same in both
/// passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Structure {
    size: (usize, usize),
    lookahead: u16,
    b_frames: u8,
    key_frame_interval: u32,
}

impl Structure {
    fn of(settings: &Settings) -> Structure {
        Structure {
            size: (settings.width, settings.height),
            lookahead: settings.lookahead,
            b_frames: settings.b_frames,
            key_frame_interval: settings.key_frame_interval,
        }
    }
}

impl Analysis {
    /// How many frames the video has.
    pub fn frames(&self) -> usize {
        self.frames.len()
    }

    /// The role of each image.
    pub(super) fn roles(&self) -> Vec<Role> {
        let mut roles = vec![Role::P; self.frames.len()];
        for frame in &self.frames {
            roles[frame.number] = frame.role;
        }
        roles
    }
}

/// The first line of an analysis as text. The number changes with the format.
const TITLE: &str = "r264-tracer first pass 1";

const NAMES: [(&str, Role); 4] = [
    ("key", Role::Key),
    ("p", Role::P),
    ("bref", Role::BReference),
    ("b", Role::B),
];

impl fmt::Display for Analysis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Structure {
            size,
            lookahead,
            b_frames,
            key_frame_interval,
        } = self.structure;
        writeln!(f, "{TITLE}")?;
        writeln!(f, "size {} {}", size.0, size.1)?;
        writeln!(f, "frames {lookahead} {b_frames} {key_frame_interval}")?;
        for frame in &self.frames {
            let (name, _) = NAMES[kind(frame.role)];
            let Measured {
                number,
                quantizer,
                bits,
                ..
            } = frame;
            writeln!(f, "{name} {number} {quantizer} {bits}")?;
        }
        // Without this line, a part is missing.
        writeln!(f, "end {}", self.frames.len())
    }
}

impl FromStr for Analysis {
    type Err = EncodeError;

    fn from_str(text: &str) -> Result<Analysis, EncodeError> {
        read(text).ok_or(EncodeError::InvalidAnalysis)
    }
}

fn read(text: &str) -> Option<Analysis> {
    fn number<T: FromStr>(text: Option<&str>) -> Option<T> {
        text?.parse().ok()
    }
    let mut lines = text.lines();
    if lines.next()?.trim_end() != TITLE {
        return None;
    }
    let mut fields = |name: &str| {
        let mut fields = lines.next()?.split_whitespace();
        (fields.next()? == name).then_some(fields)
    };
    let mut size = fields("size")?;
    let mut structure = fields("frames")?;
    let structure = Structure {
        size: (number(size.next())?, number(size.next())?),
        lookahead: number(structure.next())?,
        b_frames: number(structure.next())?,
        key_frame_interval: number(structure.next())?,
    };
    let mut frames = Vec::new();
    for line in lines {
        let mut fields = line.split_whitespace();
        let name = fields.next()?;
        if name == "end" {
            let is_complete = number(fields.next()) == Some(frames.len());
            return is_complete
                .then_some(Analysis { structure, frames })
                .filter(is_whole);
        }
        let (_, role) = NAMES.into_iter().find(|entry| entry.0 == name)?;
        frames.push(Measured {
            number: number(fields.next())?,
            role,
            quantizer: number(fields.next()).filter(|q| (0.0..=LARGEST as f32).contains(q))?,
            bits: number(fields.next())?,
        });
    }
    None
}

/// Whether each image is there once.
fn is_whole(analysis: &Analysis) -> bool {
    let mut found = vec![false; analysis.frames.len()];
    let mut numbers = analysis.frames.iter().map(|frame| frame.number);
    numbers.all(|number| {
        let found = found.get_mut(number);
        found.is_some_and(|found| !std::mem::replace(found, true))
    })
}

/// Looks at a video to find out how it can reach a bit rate.
///
/// ```
/// use r264_tracer::encoder::{Encoder, FirstPass, Image, RateControl, Settings};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut settings = Settings::new(64, 48);
/// settings.frame_rate = Some((24, 1));
/// settings.rate_control = RateControl::Bitrate(50_000);
/// let grey = [128; 64 * 48 * 3 / 2];
/// let image = Image::from_i420(&grey, 64, 48)?;
///
/// let mut first_pass = FirstPass::new(settings.clone())?;
/// for _ in 0..10 {
///     first_pass.add(&image)?;
/// }
/// let analysis = first_pass.finish();
///
/// // The second pass needs the same images again.
/// let mut encoder = Encoder::with_analysis(settings, &analysis)?;
/// for number in 0..10 {
///     encoder.encode(&image, number)?;
/// }
/// encoder.flush();
/// let packets: Vec<_> = std::iter::from_fn(|| encoder.next_packet()).collect();
/// assert_eq!(packets.len(), 10);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct FirstPass {
    encoder: Encoder,
    structure: Structure,
}

impl FirstPass {
    /// Prepares for a video. The settings need [`RateControl::Bitrate`], and should be those
    /// of the second pass. The result is best if the bit rate is about the same.
    /// [`Settings::speed`] hardly matters here.
    pub fn new(settings: Settings) -> Result<FirstPass, EncodeError> {
        // Mistakes should not show up only in the second pass.
        settings.check()?;
        if !matches!(settings.rate_control, RateControl::Bitrate(_)) {
            return Err(EncodeError::InvalidSetting("rate_control"));
        }
        let structure = Structure::of(&settings);
        let settings = Settings {
            max_bitrate: None,
            ..settings
        };
        let rate = Rate::new(&settings, COARSEST);
        let effort = EFFORTS[usize::from(settings.speed)].rough();
        let mut encoder = Encoder::with(settings, rate, effort)?;
        encoder.measured = Some(Vec::new());
        Ok(FirstPass { encoder, structure })
    }

    /// Looks at the next image.
    pub fn add(&mut self, image: &Image) -> Result<(), EncodeError> {
        self.encoder.encode(image, 0)?;
        self.encoder.packets.clear();
        Ok(())
    }

    /// Gives the result after the last image.
    pub fn finish(mut self) -> Analysis {
        self.encoder.flush();
        Analysis {
            structure: self.structure,
            frames: self.encoder.measured.take().unwrap_or_default(),
        }
    }
}

/// What the second pass knows about the buffer of decoders.
#[derive(Debug, Clone, Copy)]
pub(super) struct Buffer {
    pub size: f64,
    /// Bits that are in it before the next picture is taken out.
    pub fill: f64,
    /// Bits that arrive during a frame.
    pub per_frame: f64,
}

/// Of the frames so far for each kind: real bits, and expected ones.
pub(super) type Sums = [(f64, f64); 4];

/// The quantizer, and the place from which on it has to be found again.
pub(super) type Plan = (f64, usize);

/// What the second pass knows about the video.
pub(super) struct Budget {
    frames: Vec<Measured>,
    /// The place of each image among them.
    places: Vec<usize>,
    /// The bits that the video should have.
    wanted: f64,
    buffer_at_start: Option<Buffer>,
}

impl Budget {
    /// Returns what stands for the frames so far as well.
    pub fn new(
        analysis: &Analysis,
        settings: &Settings,
        per_frame: f64,
        buffer: Option<Buffer>,
    ) -> Result<(Budget, Sums), EncodeError> {
        if analysis.structure != Structure::of(settings) {
            return Err(EncodeError::OtherVideo);
        }
        let frames = analysis.frames.clone();
        let mut places = vec![0; frames.len()];
        for (place, frame) in frames.iter().enumerate() {
            places[frame.number] = place;
        }
        let budget = Budget {
            places,
            wanted: per_frame * frames.len() as f64,
            buffer_at_start: buffer,
            frames,
        };
        // At first only the relation between the two matters.
        let mut sums = REST.map(|rest| (rest, 1.0));
        let step = step(budget.solve(&sums, 0, budget.wanted, buffer));
        let (mut counts, mut sizes) = ([0.0; 4], [0.0; 4]);
        for frame in &budget.frames {
            counts[kind(frame.role)] += 1.0;
            sizes[kind(frame.role)] += frame.need() / step;
        }
        for (i, sums) in sums.iter_mut().enumerate() {
            let average = f64::max(sizes[i] / f64::max(counts[i], 1.0), 1.0);
            *sums = (TRUST * average * sums.0, TRUST * average * sums.1);
        }
        Ok((budget, sums))
    }

    pub fn has(&self, number: usize) -> bool {
        number < self.places.len()
    }

    /// Bits that an image is likely to have with a step of 1, if it has the same role as in
    /// the first pass.
    pub fn bits(&self, sums: &Sums, number: usize, role: Role) -> Option<f64> {
        let frame = &self.frames[*self.places.get(number)?];
        (frame.role == role).then(|| need(sums, frame))
    }

    /// The quantizer for an image.
    pub fn choose(&self, plan: &mut Option<Plan>, number: usize, past: &Past) -> Option<f64> {
        let place = *self.places.get(number)?;
        if let Some((quantizer, end)) = *plan {
            if place < end {
                return Some(quantizer);
            }
        }
        let right = self.solve(&past.sums, 0, self.wanted, self.buffer_at_start);
        let exact = self.solve(&past.sums, place, self.wanted - past.spent, past.buffer);
        let quantizer = exact.clamp(right - TOLERANCE, right + TOLERANCE);
        let quantizer = quantizer.clamp(0.0, LARGEST);
        let rest = self.frames.len() - place;
        *plan = Some((quantizer, place + 1 + rest / REPLANNING));
        Some(quantizer)
    }

    /// Finds the quantizer with which the frames from a place on have a number of bits.
    fn solve(&self, sums: &Sums, from: usize, wanted: f64, buffer: Option<Buffer>) -> f64 {
        let frames = self.frames[from..].iter();
        let needs: Vec<f64> = frames.map(|frame| need(sums, frame)).collect();
        let (mut low, mut high) = (0.0, LARGEST);
        while high - low > 0.02 {
            let middle = (low + high) / 2.0;
            match size(&needs, middle, buffer) > wanted {
                true => low = middle,
                false => high = middle,
            }
        }
        (low + high) / 2.0
    }

    /// Learns from a picture.
    pub fn learn(&self, sums: &mut Sums, number: usize, role: Role, quantizer: f64, bits: f64) {
        let Some(&place) = self.places.get(number) else {
            return;
        };
        let frame = &self.frames[place];
        if frame.role == role {
            let sums = &mut sums[kind(role)];
            sums.0 += bits;
            sums.1 += frame.need() / step(quantizer);
        }
    }
}

/// The bits of a frame with a step of 1, after those so far.
fn need(sums: &Sums, frame: &Measured) -> f64 {
    let (real, expected) = sums[kind(frame.role)];
    frame.need() * real / expected
}

/// The size of pictures with a quantizer. Where the buffer does not have enough for them,
/// they are going to get a coarser one.
fn size(needs: &[f64], quantizer: f64, buffer: Option<Buffer>) -> f64 {
    let step = step(quantizer);
    let Some(mut buffer) = buffer else {
        return needs.iter().sum::<f64>() / step;
    };
    let mut sum = 0.0;
    for need in needs {
        let allowed = (buffer.fill - RESERVE * buffer.size).max(0.0);
        let bits = (need / step).min(allowed);
        sum += bits;
        buffer.fill = (buffer.fill - bits + buffer.per_frame).min(buffer.size);
    }
    sum
}
