//! The CABAC arithmetic encoder (clause 9.3.4).

use crate::cabac::{
    CODED, Contexts, LAST, LEVEL, SIGNIFICANCE_8X8, SIGNIFICANT, next_context, range_lps,
};

/// `ctxBlockCat` of the chroma DC levels.
const CHROMA_DC: usize = 3;
/// That of 8x8 luma blocks.
const LUMA_8X8: usize = 5;

/// Writes symbols at the end of a byte vector.
pub(super) struct CabacEncoder {
    contexts: Contexts,
    bytes: Vec<u8>,
    /// `codILow`: 10 bits, and above them `pending` bits that are complete.
    low: u64,
    /// `codIRange`.
    range: u32,
    /// Starts at -1, because the very first bit is always 0 and left out.
    pending: i32,
    /// The latest byte that is not 255, and how many of those follow it. A carry
    /// can still change them.
    held: Option<u8>,
    full_bytes: usize,
}

/// What it takes to go back to an earlier moment.
pub(super) struct Checkpoint {
    contexts: Contexts,
    len: usize,
    low: u64,
    range: u32,
    pending: i32,
    held: Option<u8>,
    full_bytes: usize,
}

impl CabacEncoder {
    /// Continues after `bytes`.
    pub fn new(bytes: Vec<u8>, contexts: Contexts) -> CabacEncoder {
        CabacEncoder {
            contexts,
            bytes,
            low: 0,
            range: 510,
            pending: -1,
            held: None,
            full_bytes: 0,
        }
    }

    pub fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            contexts: self.contexts,
            len: self.bytes.len(),
            low: self.low,
            range: self.range,
            pending: self.pending,
            held: self.held,
            full_bytes: self.full_bytes,
        }
    }

    pub fn go_back(&mut self, to: Checkpoint) {
        self.contexts = to.contexts;
        self.bytes.truncate(to.len);
        self.low = to.low;
        self.range = to.range;
        self.pending = to.pending;
        self.held = to.held;
        self.full_bytes = to.full_bytes;
    }

    /// How many bits there are so far, give or take a few.
    pub fn bit_count(&self) -> usize {
        let bytes = self.bytes.len() + usize::from(self.held.is_some()) + self.full_bytes;
        (bytes * 8).saturating_add_signed(self.pending as isize)
    }

    /// Shifts complete bits out of the 10 that are in use.
    #[inline]
    fn shift(&mut self, count: u32) {
        self.low <<= count;
        self.pending += count as i32;
        while self.pending >= 8 {
            self.pending -= 8;
            let position = 10 + self.pending;
            let byte = (self.low >> position) as u32;
            self.low &= (1 << position) - 1;
            self.put(byte);
        }
    }

    /// Takes the next byte, with a carry into those before it in bit 8.
    fn put(&mut self, byte: u32) {
        if byte == 0xff {
            self.full_bytes += 1;
            return;
        }
        self.release((byte >> 8) as u8);
        self.held = Some(byte as u8);
    }

    /// Writes the bytes that were waiting for a carry.
    fn release(&mut self, carry: u8) {
        if let Some(held) = self.held.take() {
            self.bytes.push(held + carry);
        }
        let full_bytes = std::mem::take(&mut self.full_bytes);
        let new_len = self.bytes.len() + full_bytes;
        self.bytes.resize(new_len, 0xff_u8.wrapping_add(carry));
    }

    /// `EncodeDecision`.
    #[inline]
    pub fn decision(&mut self, context: usize, bin: bool) {
        let state = self.contexts[context];
        let lps = range_lps(state, self.range);
        self.range -= lps;
        let is_mps = (state & 1 == 1) == bin;
        if !is_mps {
            self.low += u64::from(self.range);
            self.range = lps;
        }
        self.contexts[context] = next_context(state, is_mps);
        let shift = self.range.leading_zeros() - 23;
        self.range <<= shift;
        self.shift(shift);
    }

    /// `EncodeBypass`.
    #[inline]
    pub fn bypass(&mut self, bin: bool) {
        self.low <<= 1;
        if bin {
            self.low += u64::from(self.range);
        }
        // What is left of the shift.
        self.pending += 1;
        self.shift(0);
    }

    /// `EncodeTerminate`. After a 1, either [`CabacEncoder::pcm_samples`] or
    /// [`CabacEncoder::finish`] has to follow.
    pub fn terminate(&mut self, bin: bool) {
        self.range -= 2;
        if bin {
            self.low += u64::from(self.range);
            self.flush();
        } else if self.range < 256 {
            self.range <<= 1;
            self.shift(1);
        }
    }

    /// `EncodeFlush`. The last bit it writes is a one, which is also the stop bit
    /// at the end of a slice. Zeros fill up the last byte.
    fn flush(&mut self) {
        self.shift(7);
        self.low |= 1 << 7;
        // Only the upper three of the ten bits count.
        self.low &= !0x7f;
        self.shift(3);
        let unused = (8 - self.pending).rem_euclid(8);
        self.shift(unused as u32);
        self.release(0);
    }

    /// Writes the samples of an I_PCM macroblock and starts anew after them.
    pub fn pcm_samples<'a>(&mut self, rows: impl Iterator<Item = &'a [u8]>) {
        rows.for_each(|row| self.bytes.extend_from_slice(row));
        self.low = 0;
        self.range = 510;
        self.pending = -1;
    }

    /// All bytes, after the end of the slice was coded.
    pub fn finish(self) -> Vec<u8> {
        self.bytes
    }

    /// Exp-Golomb suffix of order `k` (clause 9.3.2.3).
    fn exp_golomb(&mut self, mut k: u32, mut value: u32) {
        while value >= 1 << k {
            self.bypass(true);
            value -= 1 << k;
            k += 1;
        }
        self.bypass(false);
        for i in (0..k).rev() {
            self.bypass(value >> i & 1 == 1);
        }
    }

    /// One component of a motion vector difference, with the arguments of the
    /// function that reads it.
    pub fn motion_vector_difference(&mut self, first: usize, increment: usize, value: i32) {
        let magnitude = value.unsigned_abs();
        self.decision(first + increment, magnitude > 0);
        if magnitude == 0 {
            return;
        }
        for i in 1..magnitude.min(9) {
            self.decision(first + (i as usize + 2).min(6), true);
        }
        if magnitude < 9 {
            self.decision(first + (magnitude as usize + 2).min(6), false);
        } else {
            self.exp_golomb(3, magnitude - 9);
        }
        self.bypass(value < 0);
    }

    /// `residual_block_cabac()` in frame macroblocks. `category` is `ctxBlockCat`
    /// and `increment` belongs to `coded_block_flag`. 8x8 blocks have no such flag,
    /// and need a level.
    pub fn residual_block(&mut self, category: usize, increment: Option<usize>, levels: &[i16]) {
        let last = levels.iter().rposition(|&level| level != 0);
        if let Some(increment) = increment {
            self.decision(CODED[0][category] + increment, last.is_some());
        }
        let Some(last) = last else { return };
        let end = levels.len() - 1;
        for (i, &level) in levels[..=last].iter().enumerate().take(end) {
            let increments = match category {
                CHROMA_DC => (i.min(2), i.min(2)),
                LUMA_8X8 => SIGNIFICANCE_8X8[i],
                _ => (i, i),
            };
            self.decision(SIGNIFICANT[0][0][category] + increments.0, level != 0);
            if level != 0 {
                self.decision(LAST[0][0][category] + increments.1, i == last);
            }
        }

        let first = LEVEL[0][category];
        let max_above_one = if category == CHROMA_DC { 3 } else { 4 };
        let (mut ones, mut above_one) = (0, 0);
        for &level in levels[..=last].iter().rev().filter(|&&level| level != 0) {
            let magnitude = u32::from(level.unsigned_abs());
            let increment = if above_one > 0 { 0 } else { (1 + ones).min(4) };
            self.decision(first + increment, magnitude > 1);
            if magnitude > 1 {
                let context = first + 5 + above_one.min(max_above_one);
                for _ in 2..magnitude.min(15) {
                    self.decision(context, true);
                }
                if magnitude < 15 {
                    self.decision(context, false);
                } else {
                    self.exp_golomb(0, magnitude - 15);
                }
                above_one += 1;
            } else {
                ones += 1;
            }
            self.bypass(level < 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitReader;
    use crate::cabac::{Cabac, initial_contexts};

    /// A sequence of numbers that looks random.
    fn numbers(mut seed: u32) -> impl FnMut(u32) -> u32 {
        move |below| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) % below
        }
    }

    #[test]
    fn symbols_can_be_decoded() {
        for seed in 0..50 {
            let contexts = initial_contexts(0, 26);
            let mut next = numbers(seed);
            // Rare ones and common ones, which make long runs of equal bits.
            let share = next(100);
            let symbols: Vec<_> = (0..5000)
                .map(|_| (next(20), next(30) as usize, next(100) < share))
                .collect();
            let mut encoder = CabacEncoder::new(vec![0xab], contexts);
            for &(kind, context, bin) in &symbols {
                match kind {
                    0 => encoder.terminate(false),
                    1..5 => encoder.bypass(bin),
                    _ => encoder.decision(context, bin),
                }
            }
            encoder.terminate(true);
            let bytes = encoder.finish();
            assert_eq!(bytes[0], 0xab);
            let reader = BitReader::new(&bytes[1..]);
            let mut decoder = Cabac::new(reader, contexts).unwrap();
            for &(kind, context, bin) in &symbols {
                match kind {
                    0 => assert!(!decoder.terminate()),
                    1..5 => assert_eq!(decoder.bypass(), bin),
                    _ => assert_eq!(decoder.decision(context), bin),
                }
            }
            assert!(decoder.terminate());
            assert!(!decoder.is_overrun());
        }
    }

    #[test]
    fn levels_and_vectors_can_be_decoded() {
        let contexts = initial_contexts(1, 30);
        let mut next = numbers(1);
        let mut encoder = CabacEncoder::new(Vec::new(), contexts);
        let mut blocks = Vec::new();
        for i in 0..2000 {
            let category = i % 6;
            let len = [16, 15, 16, 4, 15, 64][category];
            let largest = [1, 2, 20, 5000][next(4) as usize];
            let one_in = 1 + next(6);
            let mut level = || match next(one_in) {
                0 => next(2 * largest + 1) as i16 - largest as i16,
                _ => 0,
            };
            let mut levels: Vec<i16> = (0..len).map(|_| level()).collect();
            let increment = (category != LUMA_8X8).then_some(1);
            if increment.is_none() && levels.iter().all(|&level| level == 0) {
                levels[63] = 1;
            }
            let before = encoder.checkpoint();
            // What was taken back must not leave a trace.
            encoder.residual_block(0, Some(1), &[3; 4]);
            encoder.motion_vector_difference(40, 0, 77);
            encoder.go_back(before);
            encoder.residual_block(category, increment, &levels);
            encoder.motion_vector_difference(47, 2, levels[0].into());
            blocks.push(levels);
        }
        encoder.terminate(true);
        let bytes = encoder.finish();
        let mut decoder = Cabac::new(BitReader::new(&bytes), contexts).unwrap();
        for (i, block) in blocks.iter().enumerate() {
            let mut levels = vec![0; block.len()];
            let range = (0, block.len() - 1);
            let increment = (i % 6 != LUMA_8X8).then_some(1);
            decoder
                .residual_block(0, i % 6, increment, false, range, &mut levels)
                .unwrap();
            let block: Vec<i32> = block.iter().copied().map(i32::from).collect();
            assert_eq!(levels, block);
            assert_eq!(decoder.motion_vector_difference(47, 2), Ok(block[0]));
        }
        assert!(decoder.terminate());
    }
}
