//! Rate control: which quantizer a picture gets, so that the stream has the bit rate
//! that was asked for and decoders with a limited buffer can keep up.

use std::collections::VecDeque;

use super::lookahead::Role;
use super::passes::{Analysis, Budget, Buffer, Plan, Sums};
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

/// For how many pictures at most the sizes only count later, if there is a bit rate or a buffer.
/// One more than that can be at work at the same time.
const LONGEST_DELAY: usize = 16;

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

/// What is known after a number of pictures.
#[derive(Debug, Clone, Copy)]
pub(super) struct Past {
    /// Bits for a difference of 1 with a step of 1, for each kind of picture.
    factors: [f64; 4],
    /// How many bits the frames so far would have had with a step of 1, and how many
    /// frames that are. Both fade over time.
    history: (f64, f64),
    /// The bits of all frames so far, and their number.
    pub spent: f64,
    frames: f64,
    pub buffer: Option<Buffer>,
    /// See [`Budget`].
    pub sums: Sums,
}

/// A picture that has a quantizer, but does not count for the next ones yet.
struct Open {
    expected: Expected,
    quantizer: f64,
    /// How often it was too large already, and the bits that it had then with a step of 1.
    tries: u32,
    found: Option<f64>,
    /// How many bits it has, once that is known.
    bits: Option<f64>,
    /// See [`Rate::plan`]. This is from before it got its quantizer.
    plan: Option<Plan>,
}

/// Several pictures can be at work at the same time. How many that are depends on the number of
/// threads, but the stream must not. So the sizes of the last ones never count, even if they are
/// known already. Estimates take their place.
pub(super) struct Rate {
    /// The quantizer if there is no bit rate to reach.
    quantizer: f64,
    /// The coarsest one for a bit rate, unless the buffer needs a coarser one.
    coarsest: f64,
    /// Bits for each frame and frames in a second, if there is a bit rate to reach.
    target: Option<(f64, f64)>,
    /// In the second of two passes.
    budget: Option<Budget>,
    /// What the second pass has decided about the next pictures.
    plan: Option<Plan>,
    /// How many pictures have a quantizer.
    count: usize,
    /// Those that do not count yet, in decoding order.
    open: VecDeque<Open>,
    /// After the pictures before those.
    past: Past,
    /// After all pictures whose sizes are known. Only the buffer needs this.
    latest: Past,
}

/// Of how many pictures before one the sizes count, if there are `count`. At the start, there is
/// most to learn.
fn known(count: usize) -> usize {
    count - (count / 2).min(LONGEST_DELAY)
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

impl Past {
    /// Bits that a picture is likely to have with a step of 1.
    fn bits(&self, picture: &Expected, budget: Option<&Budget>) -> f64 {
        let known = budget.and_then(|b| b.bits(&self.sums, picture.number, picture.role));
        known.unwrap_or(self.factors[kind(picture.role)] * picture.difference)
    }

    /// Goes on after a picture.
    fn count(&mut self, quantizer: f64, bits: f64) {
        self.history = (
            self.history.0 * MEMORY + bits * step(quantizer),
            self.history.1 * MEMORY + 1.0,
        );
        self.spent += bits;
        self.frames += 1.0;
        if let Some(buffer) = &mut self.buffer {
            buffer.fill = (buffer.fill - bits).max(0.0) + buffer.per_frame;
            buffer.fill = buffer.fill.min(buffer.size);
        }
    }

    /// The same if its size is not only an estimate, but something to learn from.
    fn learn(&mut self, picture: &Expected, quantizer: f64, bits: f64, budget: Option<&Budget>) {
        // Tiny pictures say little about others.
        let factor = bits * step(quantizer) / picture.difference.max(1.0);
        let old = &mut self.factors[kind(picture.role)];
        let factor = factor.clamp(*old / 4.0, *old * 4.0);
        *old = (*old * LEARNING + factor * (1.0 - LEARNING)).max(1e-3);
        if let Some(budget) = budget {
            budget.learn(
                &mut self.sums,
                picture.number,
                picture.role,
                quantizer,
                bits,
            );
        }
        self.count(quantizer, bits);
    }
}

impl Rate {
    /// A bit rate only makes sense with a frame rate, which has to be there then. `coarsest` is
    /// the coarsest quantizer that it can lead to.
    pub fn new(settings: &Settings, coarsest: f64) -> Rate {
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
        let past = Past {
            // From real videos.
            factors: [5.8, 5.0, 2.5, 1.5],
            history: (0.0, 0.0),
            spent: 0.0,
            frames: 0.0,
            buffer,
            sums: Sums::default(),
        };
        Rate {
            quantizer,
            coarsest,
            target,
            budget: None,
            plan: None,
            count: 0,
            open: VecDeque::new(),
            past,
            latest: past,
        }
    }

    /// The same for the second of two passes, which needs a bit rate.
    pub fn with_analysis(settings: &Settings, analysis: &Analysis) -> Result<Rate, EncodeError> {
        let mut rate = Rate::new(settings, LARGEST);
        let Some((per_frame, _)) = rate.target else {
            return Err(EncodeError::InvalidSetting("rate_control"));
        };
        let (budget, sums) = Budget::new(analysis, settings, per_frame, rate.past.buffer)?;
        rate.budget = Some(budget);
        rate.past.sums = sums;
        rate.latest = rate.past;
        Ok(rate)
    }

    /// Whether the first pass had an image, if there was one.
    pub fn knows(&self, number: usize) -> bool {
        self.budget.as_ref().is_none_or(|budget| budget.has(number))
    }

    /// How many pictures before the next one can be without a size so far.
    pub fn most_open(&self) -> usize {
        match self.target.is_some() || self.past.buffer.is_some() {
            true => self.count - known(self.count),
            false => usize::MAX,
        }
    }

    /// The quantizer for the first of these pictures, which are in decoding order. It is the next
    /// one, and there have to be sizes for all but the last [`Rate::most_open`] before it.
    pub fn choose(&mut self, pictures: &[Expected]) -> f64 {
        if self.most_open() == usize::MAX {
            return self.quantizer;
        }
        let budget = self.budget.as_ref();
        let first = self.count - self.open.len();
        let mut past = self.past;
        for (number, open) in (first..).zip(&self.open) {
            match open.bits.filter(|_| number < known(self.count)) {
                Some(bits) => past.learn(&open.expected, open.quantizer, bits, budget),
                None => {
                    let bits = open.found;
                    let bits = bits.unwrap_or_else(|| past.bits(&open.expected, budget));
                    past.count(open.quantizer, bits / step(open.quantizer));
                }
            }
        }
        let plan = self.plan;
        let quantizer = self.choose_after(&past, pictures);
        self.open.push_back(Open {
            expected: pictures[0],
            quantizer,
            tries: 0,
            found: None,
            bits: None,
            plan,
        });
        self.count += 1;
        quantizer
    }

    fn choose_after(&mut self, past: &Past, pictures: &[Expected]) -> f64 {
        let (first, budget) = (pictures[0].number, self.budget.as_ref());
        let mut quantizer = self.quantizer;
        if let Some(known) = budget.and_then(|budget| budget.choose(&mut self.plan, first, past)) {
            quantizer = known;
        } else if let Some((per_frame, per_second)) = self.target {
            // With this step, the frames of the recent past and the near future
            // together have the bit rate.
            let ahead = pictures.iter().map(|picture| past.bits(picture, budget));
            let frames = past.history.1 + pictures.len() as f64;
            let even = (past.history.0 + ahead.sum::<f64>()) / (per_frame * frames);
            // The longer the video, the more time there is to make up for the rest.
            let time = (past.frames / per_second).max(1.0);
            let tolerated = TOLERANCE * time.sqrt() * per_frame * per_second;
            let excess = (past.spent - past.frames * per_frame) / tolerated;
            let wanted = even * (1.0 + excess).clamp(0.5, 2.0);
            quantizer = (5.0 * wanted.max(1e-9).log2()).clamp(0.0, self.coarsest);
        }
        self.sustainable(past, pictures, quantizer)
    }

    /// The quantizer, or a coarser one if the buffer is not likely to stay full enough.
    fn sustainable(&self, past: &Past, pictures: &[Expected], mut quantizer: f64) -> f64 {
        while quantizer < LARGEST && !self.is_sustainable(past, pictures, quantizer) {
            quantizer += 0.5;
        }
        quantizer.min(LARGEST)
    }

    /// Whether the buffer is likely to stay full enough with a quantizer.
    fn is_sustainable(&self, past: &Past, pictures: &[Expected], quantizer: f64) -> bool {
        let Some(Buffer {
            size,
            mut fill,
            per_frame,
        }) = past.buffer
        else {
            return true;
        };
        pictures.iter().all(|picture| {
            fill -= past.bits(picture, self.budget.as_ref()) / step(quantizer);
            let is_enough = fill >= size * RESERVE;
            fill = (fill + per_frame).min(size);
            is_enough
        })
    }

    /// Takes the size of the first picture that had none so far. `pictures` are the same as for
    /// [`Rate::choose`].
    ///
    /// Returns a coarser quantizer if it turned out too large for the buffer, or so large that
    /// the others would not have enough. Then it has to be encoded again, and those after it
    /// need a new quantizer.
    pub fn finish(&mut self, pictures: &[Expected], bits: usize) -> Option<f64> {
        let place = self.open.iter().position(|open| open.bits.is_none())?;
        let Open {
            quantizer, tries, ..
        } = self.open[place];
        let bits = bits as f64;
        if let Some(coarser) = self.retry(pictures, quantizer, bits, tries) {
            if let Some(next) = self.open.get(place + 1) {
                self.plan = next.plan;
            }
            self.count -= self.open.len() - place - 1;
            self.open.truncate(place + 1);
            let first = &mut self.open[place];
            first.tries += 1;
            first.found = Some(bits * step(quantizer));
            first.quantizer = coarser;
            return Some(coarser);
        }
        self.open[place].bits = Some(bits);
        let budget = self.budget.as_ref();
        self.latest.learn(&pictures[0], quantizer, bits, budget);
        // Nothing goes back to a picture before the next one.
        let first = self.count - self.open.len();
        for _ in first..known(first + place + 1) {
            if let Some(Open {
                expected,
                quantizer,
                bits: Some(bits),
                ..
            }) = self.open.pop_front()
            {
                self.past.learn(&expected, quantizer, bits, budget);
            }
        }
        None
    }

    fn retry(
        &mut self,
        pictures: &[Expected],
        quantizer: f64,
        bits: f64,
        tries: u32,
    ) -> Option<f64> {
        let excess = bits / self.latest.buffer?.fill.max(1.0);
        let is_too_large = excess > 1.0;
        if quantizer >= LARGEST || (!is_too_large && tries >= MOST_RETRIES) {
            return None;
        }
        let first = &pictures[0];
        let factor = bits * step(quantizer) / first.difference.max(1.0);
        let old = &mut self.latest.factors[kind(first.role)];
        *old = old.max(factor);
        if !is_too_large && self.is_sustainable(&self.latest, pictures, quantizer) {
            return None;
        }
        let coarser = quantizer + (5.0 * excess.log2()).max(1.0);
        Some(self.sustainable(&self.latest, pictures, coarser))
    }
}
