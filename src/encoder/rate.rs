//! Rate control: which quantizer a picture gets, so that the stream has the bit rate
//! that was asked for and decoders with a limited buffer can keep up.

use super::lookahead::Role;
use super::passes::{Analysis, Budget, Buffer};
use super::{EncodeError, MaxBitrate, Profile, RateControl, Settings};

/// How full the buffer of the decoder is when it starts (the rest arrives while it
/// shows the first frames).
const FULL_AT_START: f64 = 0.9;

/// How full it should stay, so that there is room for mistakes.
pub(super) const RESERVE: f64 = 0.1;

/// How much the frames before count less with each new one.
const MEMORY: f64 = 0.995;

/// The same for how many bits pictures have compared to what was expected.
const LEARNING: f64 = 0.5;

/// How often a picture may be encoded again only because those after it would have too few
/// bits.
const MOST_RETRIES: u32 = 2;

/// Within how many seconds the bit rate may differ from what was asked for before it
/// matters much.
const TOLERANCE: f64 = 2.0;

/// The quantizer that quality 0 stands for. Most macroblocks get a finer one than their
/// picture, because others reuse them. With this, a number means about the same quality as
/// in other encoders.
const BEST_QUALITY: f64 = 5.0;

/// How much finer the quantizer has to be for the same quality if errors in fine detail count
/// less, with the larger steps that the High profile has for them, and without those.
const FOR_DETAIL: [f64; 2] = [1.75, 1.0];

/// The coarsest quantizer of a picture. Above 51, more and more of its macroblocks have
/// the coarsest one there is.
pub(super) const LARGEST: f64 = 51.0 + BEST_QUALITY;

/// What bits are divided by with a quantizer, apart from a constant factor. They go down
/// faster than levels, which halve every 6 steps.
pub(super) fn step(quantizer: f64) -> f64 {
    (quantizer / 5.0).exp2()
}

/// A picture that is going to be encoded.
#[derive(Debug, Clone, Copy)]
pub(super) struct Expected {
    /// The number of the image in the whole video.
    pub number: usize,
    pub role: Role,
    /// How far its prediction is off, with less weight where the quantizer is
    /// going to be coarser.
    pub difference: f64,
}

pub(super) struct Rate {
    /// Fixed, or what the next picture would get.
    quantizer: f64,
    /// The coarsest one for a bit rate, unless the buffer needs a coarser one.
    pub coarsest: f64,
    /// Bits for each frame and frames in a second, if there is a bit rate to reach.
    target: Option<(f64, f64)>,
    buffer: Option<Buffer>,
    /// Bits for a difference of 1 with a step of 1, for each kind of picture.
    factors: [f64; 4],
    /// How many bits the frames so far would have had with a step of 1, and how many
    /// frames that are. Both fade over time.
    history: (f64, f64),
    /// The bits of all frames so far, and their number.
    spent: f64,
    frames: f64,
    /// In the second of two passes.
    budget: Option<Budget>,
}

/// Which of the factors is for a picture.
pub(super) fn kind(role: Role) -> usize {
    match role {
        Role::Key => 0,
        Role::P => 1,
        Role::BReference => 2,
        Role::B => 3,
    }
}

impl Rate {
    /// A bit rate only makes sense with a frame rate, which has to be there then.
    pub fn new(settings: &Settings) -> Rate {
        let per_second = settings.frame_rate.map_or(1.0, |(frames, seconds)| {
            f64::from(frames) / f64::from(seconds)
        });
        let (quantizer, target) = match settings.rate_control {
            RateControl::Quantizer(quantizer) => (quantizer.into(), None),
            RateControl::Quality(quality) => {
                let finer = match (settings.weighs_detail(), settings.profile) {
                    (false, _) => 0.0,
                    (true, Profile::High) => FOR_DETAIL[0],
                    (true, _) => FOR_DETAIL[1],
                };
                (f64::from(quality) + BEST_QUALITY - finer, None)
            }
            RateControl::Bitrate(bits) => (26.0, Some((f64::from(bits) / per_second, per_second))),
        };
        let buffer = settings.max_bitrate.map(|limit| {
            let MaxBitrate {
                bits_per_second,
                buffer,
            } = limit;
            Buffer {
                size: buffer.into(),
                fill: f64::from(buffer) * FULL_AT_START,
                per_frame: f64::from(bits_per_second) / per_second,
            }
        });
        Rate {
            quantizer,
            coarsest: LARGEST,
            target,
            buffer,
            // From real videos.
            factors: [5.8, 5.0, 2.5, 1.5],
            history: (0.0, 0.0),
            spent: 0.0,
            frames: 0.0,
            budget: None,
        }
    }

    /// The same for the second of two passes, which needs a bit rate.
    pub fn with_analysis(settings: &Settings, analysis: &Analysis) -> Result<Rate, EncodeError> {
        let mut rate = Rate::new(settings);
        let Some((per_frame, _)) = rate.target else {
            return Err(EncodeError::InvalidSetting("rate_control"));
        };
        rate.budget = Some(Budget::new(analysis, settings, per_frame, rate.buffer)?);
        Ok(rate)
    }

    /// Whether the first pass had an image, if there was one.
    pub fn knows(&self, number: usize) -> bool {
        self.budget.as_ref().is_none_or(|budget| budget.has(number))
    }

    /// Bits that a picture is likely to have with a step of 1.
    fn bits(&self, picture: &Expected) -> f64 {
        let known = self.budget.as_ref();
        let known = known.and_then(|budget| budget.bits(picture.number, picture.role));
        known.unwrap_or(self.factors[kind(picture.role)] * picture.difference)
    }

    /// The quantizer for the first of these pictures, which are in decoding order.
    pub fn choose(&mut self, pictures: &[Expected]) -> f64 {
        let first = pictures[0].number;
        let budget = self.budget.as_mut();
        if let Some(quantizer) = budget.and_then(|b| b.choose(first, self.spent, self.buffer)) {
            self.quantizer = quantizer;
        } else if let Some((per_frame, per_second)) = self.target {
            // With this step, the frames of the recent past and the near future
            // together have the bit rate.
            let ahead: f64 = pictures.iter().map(|picture| self.bits(picture)).sum();
            let frames = self.history.1 + pictures.len() as f64;
            let even = (self.history.0 + ahead) / (per_frame * frames);
            // The longer the video, the more time there is to make up for the rest.
            let time = (self.frames / per_second).max(1.0);
            let tolerated = TOLERANCE * time.sqrt() * per_frame * per_second;
            let excess = (self.spent - self.frames * per_frame) / tolerated;
            let wanted = even * (1.0 + excess).clamp(0.5, 2.0);
            self.quantizer = (5.0 * wanted.max(1e-9).log2()).clamp(0.0, self.coarsest);
        }
        self.sustainable(pictures, self.quantizer)
    }

    /// The quantizer, or a coarser one if the buffer is not likely to stay full enough.
    fn sustainable(&self, pictures: &[Expected], mut quantizer: f64) -> f64 {
        while quantizer < LARGEST && !self.is_sustainable(pictures, quantizer) {
            quantizer += 0.5;
        }
        quantizer.min(LARGEST)
    }

    /// Whether the buffer is likely to stay full enough with a quantizer.
    fn is_sustainable(&self, pictures: &[Expected], quantizer: f64) -> bool {
        let Some(Buffer {
            size,
            mut fill,
            per_frame,
        }) = self.buffer
        else {
            return true;
        };
        pictures.iter().all(|picture| {
            fill -= self.bits(picture) / step(quantizer);
            let is_enough = fill >= size * RESERVE;
            fill = (fill + per_frame).min(size);
            is_enough
        })
    }

    /// A coarser quantizer if the first of these pictures turned out too large for the
    /// buffer, or so large that the others would not have enough. `None` if all is well.
    /// `tries` is how often this was the case already.
    pub fn retry(
        &mut self,
        pictures: &[Expected],
        quantizer: f64,
        bits: usize,
        tries: u32,
    ) -> Option<f64> {
        let excess = bits as f64 / self.buffer.as_ref()?.fill.max(1.0);
        let is_too_large = excess > 1.0;
        if quantizer >= LARGEST || (!is_too_large && tries >= MOST_RETRIES) {
            return None;
        }
        let first = &pictures[0];
        let factor = bits as f64 * step(quantizer) / first.difference.max(1.0);
        let old = &mut self.factors[kind(first.role)];
        *old = old.max(factor);
        if !is_too_large && self.is_sustainable(pictures, quantizer) {
            return None;
        }
        let coarser = quantizer + (5.0 * excess.log2()).max(1.0);
        Some(self.sustainable(pictures, coarser))
    }

    /// Learns from a picture.
    pub fn add(&mut self, picture: &Expected, quantizer: f64, bits: usize) {
        let bits = bits as f64;
        let with_step_1 = bits * step(quantizer);
        // Tiny pictures say little about others.
        let factor = with_step_1 / picture.difference.max(1.0);
        let old = &mut self.factors[kind(picture.role)];
        let factor = factor.clamp(*old / 4.0, *old * 4.0);
        *old = (*old * LEARNING + factor * (1.0 - LEARNING)).max(1e-3);
        self.history = (
            self.history.0 * MEMORY + with_step_1,
            self.history.1 * MEMORY + 1.0,
        );
        if let Some(budget) = &mut self.budget {
            budget.add(picture.number, picture.role, quantizer, bits);
        }
        self.spent += bits;
        self.frames += 1.0;
        if let Some(buffer) = &mut self.buffer {
            buffer.fill = (buffer.fill - bits).max(0.0) + buffer.per_frame;
            buffer.fill = buffer.fill.min(buffer.size);
        }
    }
}
