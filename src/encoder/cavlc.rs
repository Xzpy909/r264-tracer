//! Writing levels with CAVLC (clause 9.2), the reverse of [`crate::cavlc`].

use super::bits::{BitWriter, Mark};
use crate::cavlc::{
    COEFF_TOKEN, COEFF_TOKEN_CHROMA_DC, Context, RUN_BEFORE, TOTAL_ZEROS, TOTAL_ZEROS_CHROMA_DC,
    Vlc,
};

/// The length of the code for each value, and the code as a number.
#[derive(Clone, Copy)]
struct Codes<const N: usize>([(u8, u8); N]);

impl<const N: usize> Codes<N> {
    /// Collects the codes of a table for reading.
    const fn of(table: &Vlc) -> Codes<N> {
        let mut codes = [(0, 0); N];
        let mut zeros = 0;
        while zeros < 16 {
            let mut suffix = 0;
            while suffix < 8 {
                let (len, value) = table.0[zeros][suffix];
                if len > 0 {
                    // After the zeros there is a one, and then a part of the suffix. Some
                    // codes only consist of zeros.
                    let code = match (len as usize).checked_sub(zeros + 1) {
                        Some(count) => 1 << count | suffix >> (3 - count),
                        None => 0,
                    };
                    codes[value as usize] = (len, code as u8);
                }
                suffix += 1;
            }
            zeros += 1;
        }
        Codes(codes)
    }

    const fn of_all<const M: usize>(tables: &[Vlc; M]) -> [Codes<N>; M] {
        let mut codes = [Codes([(0, 0); N]); M];
        let mut i = 0;
        while i < M {
            codes[i] = Codes::of(&tables[i]);
            i += 1;
        }
        codes
    }

    #[inline]
    fn write(&self, writer: &mut BitWriter, value: usize) {
        let (len, code) = self.0[value];
        debug_assert!(len > 0, "there is a code");
        writer.bits(len.into(), code.into());
    }
}

static TOKENS: [Codes<68>; 3] = Codes::of_all(&COEFF_TOKEN);
static TOKENS_CHROMA_DC: Codes<20> = Codes::of(&COEFF_TOKEN_CHROMA_DC);
static ZEROS: [Codes<16>; 15] = Codes::of_all(&TOTAL_ZEROS);
static ZEROS_CHROMA_DC: [Codes<4>; 3] = Codes::of_all(&TOTAL_ZEROS_CHROMA_DC);
static RUNS: [Codes<15>; 7] = Codes::of_all(&RUN_BEFORE);

/// Writes the macroblocks of a slice without arithmetic coding.
pub(super) struct CavlcEncoder {
    pub writer: BitWriter,
    /// How many macroblocks were skipped since the last one that was not.
    pub skip_run: u32,
    /// The highest `level_prefix` that the profile allows.
    longest_prefix: u32,
    /// Whether there was a level that needs a longer one.
    pub is_impossible: bool,
}

/// What it takes to go back to an earlier moment.
pub(super) struct Checkpoint {
    mark: Mark,
    skip_run: u32,
}

impl CavlcEncoder {
    /// Continues after a slice header.
    pub fn new(writer: BitWriter, is_high: bool) -> CavlcEncoder {
        CavlcEncoder {
            writer,
            skip_run: 0,
            // The reader does not expect more, and no level needs as many.
            longest_prefix: if is_high { 25 } else { 15 },
            is_impossible: false,
        }
    }

    pub fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            mark: self.writer.mark(),
            skip_run: self.skip_run,
        }
    }

    pub fn go_back(&mut self, to: Checkpoint) {
        self.writer.go_back(to.mark);
        self.skip_run = to.skip_run;
        self.is_impossible = false;
    }

    /// `mb_skip_run`, if there is one before the next macroblock or the end.
    pub fn end_of_run(&mut self) {
        self.writer.ue(std::mem::take(&mut self.skip_run));
    }

    /// `residual_block_cavlc()`.
    pub fn residual_block(&mut self, context: Context, levels: &[i16]) {
        let writer = &mut self.writer;
        // From the highest frequency to the lowest, with their places.
        let mut coded = [(0, 0); 16];
        let mut total = 0;
        for (place, &level) in levels.iter().enumerate().rev() {
            if level != 0 {
                coded[total] = (place, level);
                total += 1;
            }
        }
        let coded = &coded[..total];
        let ones = coded.iter().take(3);
        let ones = ones.take_while(|(_, level)| level.abs() == 1).count();
        let token = total * 4 + ones;
        match context {
            Context::Neighbours(count @ 0..8) => {
                let table = [0, 0, 1, 1, 2, 2, 2, 2][usize::from(count)];
                TOKENS[table].write(writer, token);
            }
            Context::Neighbours(_) => {
                let code = if total == 0 { 0b000011 } else { token - 4 };
                writer.bits(6, code as u32);
            }
            _ => TOKENS_CHROMA_DC.write(writer, token),
        }
        if total == 0 {
            return;
        }

        for &(_, level) in &coded[..ones] {
            writer.flag(level < 0);
        }
        let mut suffix_length = u32::from(total > 10 && ones < 3);
        for (i, &(_, level)) in coded.iter().enumerate().skip(ones) {
            let magnitude = u32::from(level.unsigned_abs());
            let mut code = 2 * (magnitude - 1) + u32::from(level < 0);
            if i == ones && ones < 3 {
                // It would have been another one.
                code -= 2;
            }
            // Where the codes with a prefix of 15 or more start.
            let limit = if suffix_length == 0 {
                30
            } else {
                15 << suffix_length
            };
            if code >= limit {
                let rest = code - limit + 4096;
                let size = rest.ilog2();
                let prefix = size + 3;
                self.is_impossible |= prefix > self.longest_prefix;
                writer.bits(prefix.min(31) + 1, 1);
                writer.bits(size, rest - (1 << size));
            } else if suffix_length > 0 {
                writer.bits((code >> suffix_length) + 1, 1);
                writer.bits(suffix_length, code & ((1 << suffix_length) - 1));
            } else if code >= 14 {
                writer.bits(15, 1).bits(4, code - 14);
            } else {
                writer.bits(code + 1, 1);
            }
            suffix_length = suffix_length.max(1);
            if magnitude > 3 << (suffix_length - 1) && suffix_length < 6 {
                suffix_length += 1;
            }
        }

        let mut zeros_left = coded[0].0 + 1 - total;
        if total < levels.len() {
            match levels.len() {
                4 => ZEROS_CHROMA_DC[total - 1].write(writer, zeros_left),
                _ => ZEROS[total - 1].write(writer, zeros_left),
            }
        }
        for pair in coded.windows(2) {
            if zeros_left == 0 {
                break;
            }
            let run = pair[0].0 - pair[1].0 - 1;
            RUNS[zeros_left.min(7) - 1].write(writer, run);
            zeros_left -= run;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitReader;
    use crate::cavlc::{Part, residual_block};

    #[test]
    fn blocks_can_be_read() {
        let mut seed = 1u32;
        let mut random = |below: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) % below
        };
        let blocks: Vec<_> = (0..50_000)
            .map(|_| {
                let (context, size) = match random(4) {
                    0 => (Context::ChromaDc, 4),
                    1 => (Context::Neighbours(random(17) as u8), 15),
                    _ => (Context::Neighbours(random(17) as u8), 16),
                };
                let share = random(101);
                let largest = 1 << random(15);
                let level = |_| {
                    let size = 1 + random(largest) as i16;
                    match (random(100) < share, random(2)) {
                        (false, _) => 0,
                        (_, 0) => size,
                        _ => -size,
                    }
                };
                (context, (0..size).map(level).collect::<Vec<i16>>())
            })
            .collect();
        let mut encoder = CavlcEncoder::new(BitWriter::default(), true);
        for (context, levels) in &blocks {
            encoder.residual_block(*context, levels);
        }
        assert!(!encoder.is_impossible);
        let data = encoder.writer.finish();
        let mut reader = BitReader::new(&data);
        for (context, levels) in &blocks {
            let mut read = vec![0; levels.len()];
            let count = residual_block(&mut reader, *context, Part::Whole, &mut read);
            let levels: Vec<i32> = levels.iter().copied().map(i32::from).collect();
            assert_eq!(read, levels);
            let expected = levels.iter().filter(|&&level| level != 0).count();
            assert_eq!(count, Ok(expected as u8));
        }
        assert!(!reader.more_rbsp_data());
    }

    #[test]
    fn simple_profiles_have_no_huge_levels() {
        for (level, is_impossible) in [(2063, false), (-2063, false), (2064, false), (2065, true)] {
            let mut encoder = CavlcEncoder::new(BitWriter::default(), false);
            let before = encoder.checkpoint();
            encoder.residual_block(Context::Neighbours(0), &[level, 0, 0, 0, 0]);
            assert_eq!(encoder.is_impossible, is_impossible, "{level}");
            encoder.go_back(before);
            assert!(!encoder.is_impossible);
            assert_eq!(encoder.writer.bit_count(), 0);
        }
    }
}
