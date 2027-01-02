//! How many bits the encoder would write, without doing it. This is for comparing ways to
//! code a macroblock.
//!
//! It always counts the bits of CABAC. With CAVLC there are more, but what has fewer bits with
//! one of them mostly has fewer with the other as well.

use super::cabac::Symbols;
use crate::cabac::{Contexts, next_context};

/// How many contexts there are in frame macroblocks with 4:2:0 chroma.
const CONTEXT_COUNT: usize = 460;

/// Bits for the more and for the less probable symbol in each of the 64 states, in units of
/// 1/256. These stand for probabilities from 0.5 down to 0.01875 (clause 9.3.1.2 and
/// 9.3.3.2.1.1).
#[rustfmt::skip]
static COSTS: [u16; 128] = [
    256, 256, 238, 275, 221, 294, 206, 314, 192, 333, 180, 352, 168, 371, 157, 391,
    148, 410, 139, 429, 130, 448, 122, 468, 115, 487, 108, 506, 102, 525, 96, 545,
    90, 564, 85, 583, 80, 602, 76, 622, 72, 641, 68, 660, 64, 679, 60, 699,
    57, 718, 54, 737, 51, 756, 48, 776, 46, 795, 43, 814, 41, 833, 39, 853,
    37, 872, 35, 891, 33, 910, 31, 930, 29, 949, 28, 968, 26, 987, 25, 1007,
    24, 1026, 22, 1045, 21, 1064, 20, 1084, 19, 1103, 18, 1122, 17, 1141, 16, 1161,
    15, 1180, 15, 1199, 14, 1218, 13, 1238, 12, 1257, 12, 1276, 11, 1295, 11, 1315,
    10, 1334, 10, 1353, 9, 1372, 9, 1392, 8, 1411, 8, 1430, 7, 1449, 7, 1469,
];

/// Takes symbols like the encoder for CABAC, and counts their bits.
#[derive(Clone)]
pub(super) struct BitCounter {
    contexts: [u8; CONTEXT_COUNT],
    /// In units of 1/256.
    bits: u32,
}

impl BitCounter {
    pub fn new(contexts: &Contexts) -> BitCounter {
        let contexts = contexts.first_chunk().expect("there are more");
        BitCounter {
            contexts: *contexts,
            bits: 0,
        }
    }

    /// The same without the bits so far.
    pub fn restarted(&self) -> BitCounter {
        BitCounter {
            bits: 0,
            ..self.clone()
        }
    }

    pub fn bits(&self) -> f32 {
        self.bits as f32 / 256.0
    }

    /// How many bits a symbol would have now.
    #[inline]
    pub fn cost(&self, context: usize, bin: bool) -> f32 {
        // The lowest bit of a context is the more probable symbol.
        let symbol = self.contexts[context] ^ u8::from(bin);
        f32::from(COSTS[usize::from(symbol) & 127]) / 256.0
    }
}

impl Symbols for BitCounter {
    #[inline]
    fn decision(&mut self, context: usize, bin: bool) {
        let context = &mut self.contexts[context];
        let symbol = *context ^ u8::from(bin);
        self.bits += u32::from(COSTS[usize::from(symbol) & 127]);
        *context = next_context(*context, symbol & 1 == 0);
    }

    #[inline]
    fn bypass(&mut self, _: bool) {
        self.bits += 256;
    }

    /// The end of a slice does not matter.
    fn terminate(&mut self, _: bool) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cabac::initial_contexts;
    use crate::encoder::cabac::CabacEncoder;

    #[test]
    fn costs_fit_to_probabilities() {
        for (state, costs) in COSTS.chunks_exact(2).enumerate() {
            let rare = 0.5 * (0.01875f64 / 0.5).powf(state as f64 / 63.0);
            let wanted = [1.0 - rare, rare].map(|p| (-p.log2() * 256.0).round() as u16);
            assert_eq!(costs, wanted);
        }
    }

    /// The count is close to what the encoder writes.
    #[test]
    fn counts_what_is_written() {
        let contexts = initial_contexts(1, 30);
        let mut counter = BitCounter::new(&contexts);
        let mut encoder = CabacEncoder::new(Vec::new(), contexts);
        let mut seed = 1u32;
        for _ in 0..10_000 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let value = seed >> 8;
            let (context, bin) = (value as usize % CONTEXT_COUNT, value >> 12 & 15 < 3);
            counter.decision(context, bin);
            encoder.decision(context, bin);
            counter.bypass(bin);
            encoder.bypass(bin);
        }
        let (counted, written) = (counter.bits(), encoder.bit_count() as f32);
        assert!(
            (counted / written - 1.0).abs() < 0.01,
            "{counted} {written}"
        );
    }
}
